"""
fedverify/security/snark_prover.py

Real Groth16 prover/verifier for the GradientStep circuit
(fedverify/security/circuits/gradient_step.circom), replacing the
placeholder SumCheckGKR simulator in zkp_prover.py with an actual
succinct non-interactive argument: field arithmetic, a real zk-SNARK
proving system (via snarkjs), and a real soundness guarantee from
the circuit's R1CS constraints rather than a hand-rolled consistency check.

A client that cannot produce (initial weights, batch, learning rate)
satisfying the circuit's constraints for its claimed post-training weights
cannot even generate a witness, let alone a proof -- this is enforced by
circom's `===` constraints at witness-computation time, not by a
post-hoc statistical check.

Why Groth16 and not PLONK: both were implemented and benchmarked against
this circuit (91k constraints). snarkjs's `plonk setup` scales badly
super-linearly for a circuit this size -- a 20k-constraint sub-benchmark
alone took over an hour of CPU time versus 2.7s for 2k constraints, and
the full circuit did not finish in 3+ hours. `groth16 setup` on the exact
same r1cs/ptau finished in 23.6s. This is a snarkjs PLONK-implementation
performance issue, not a property of the circuit or the environment;
Groth16 was substituted for practicality. The only real cost is that
Groth16's zkey is tied to this specific circuit (a circuit-specific trusted
setup) rather than PLONK's fully universal/updatable setup -- a non-issue
for this research prototype.

Toolchain: circom 2.x compiles the circuit to R1CS + a WASM witness
calculator; snarkjs performs the Powers-of-Tau-derived Groth16 setup,
proving, and verification. Both are invoked as subprocesses (Node.js)
from Python -- see fedverify/security/circuits/README.md for the
one-time setup commands that produced build/main_groth16.zkey.
"""

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

_CIRCUIT_DIR = Path(__file__).parent / "circuits"
_BUILD_DIR = _CIRCUIT_DIR / "build"
_PROJECT_ROOT = Path(__file__).parents[2]
# Invoke snarkjs's CLI entry point directly via `node` rather than `npx
# snarkjs`: on Windows, `npx` is a .cmd shim that subprocess.run() can't
# exec without shell=True, which silently fails with WinError 2. Calling
# node on the package's actual bin script sidesteps the platform quirk
# entirely (and is what npx would ultimately invoke anyway).
_SNARKJS_CLI = _PROJECT_ROOT / "node_modules" / "snarkjs" / "build" / "cli.cjs"

DEFAULT_WASM = _BUILD_DIR / "main_js" / "main.wasm"
DEFAULT_WITNESS_GEN = _BUILD_DIR / "main_js" / "generate_witness.js"
DEFAULT_ZKEY = _BUILD_DIR / "main_groth16.zkey"
DEFAULT_VKEY = _BUILD_DIR / "verification_key.json"


class WitnessGenerationError(RuntimeError):
    """Raised when the circuit's constraints reject the supplied inputs --
    i.e. the prover's claim is inconsistent (forged W1, tampered batch,
    wrong commitment, etc). This is the circuit-level analogue of
    ZKVerificationFilter's old 'INVALID_PROOF' rejection, except the
    rejection now happens because no satisfying assignment exists at all."""


class ProvingError(RuntimeError):
    pass


class VerificationError(RuntimeError):
    pass


@dataclass
class SnarkProof:
    proof: Dict
    public_signals: List[str]

    def serialize(self) -> str:
        return json.dumps({"proof": self.proof, "public_signals": self.public_signals})

    @classmethod
    def deserialize(cls, data: str) -> "SnarkProof":
        d = json.loads(data)
        return cls(proof=d["proof"], public_signals=d["public_signals"])


class SnarkProver:
    """
    Generates a real Groth16 proof that a GradientStep instance's private
    witness (initial weights, batch, learning rate) satisfies the compiled
    circuit's constraints for the claimed public commitments.

    Usage:
        prover = SnarkProver()
        proof = prover.generate_proof(instance.input_json)
    """

    def __init__(
        self,
        wasm_path: Path = DEFAULT_WASM,
        witness_gen_js: Path = DEFAULT_WITNESS_GEN,
        zkey_path: Path = DEFAULT_ZKEY,
    ):
        self.wasm_path = Path(wasm_path)
        self.witness_gen_js = Path(witness_gen_js)
        self.zkey_path = Path(zkey_path)

    def export_solidity_verifier(self, output_path: Path):
        """Export the verifier corresponding to this prover's local setup."""
        result = subprocess.run(
            ["node", str(_SNARKJS_CLI), "zkey", "export", "solidityverifier",
             str(self.zkey_path), str(output_path)],
            capture_output=True, text=True, cwd=str(_PROJECT_ROOT),
        )
        if result.returncode != 0 or not output_path.is_file():
            raise ProvingError(f"Solidity verifier export failed:\n{result.stderr}")

    def generate_proof(self, input_json: dict) -> SnarkProof:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            input_path = tmp_dir / "input.json"
            witness_path = tmp_dir / "witness.wtns"
            proof_path = tmp_dir / "proof.json"
            public_path = tmp_dir / "public.json"

            input_path.write_text(json.dumps(input_json))

            wgen = subprocess.run(
                ["node", str(self.witness_gen_js), str(self.wasm_path),
                 str(input_path), str(witness_path)],
                capture_output=True, text=True, cwd=str(_PROJECT_ROOT),
            )
            if wgen.returncode != 0:
                raise WitnessGenerationError(
                    "Witness generation failed -- the claimed statement is "
                    "not satisfiable by the circuit (forged/inconsistent "
                    f"inputs).\n{wgen.stderr}"
                )

            prove = subprocess.run(
                ["node", str(_SNARKJS_CLI), "groth16", "prove",
                 str(self.zkey_path), str(witness_path),
                 str(proof_path), str(public_path)],
                capture_output=True, text=True, cwd=str(_PROJECT_ROOT), shell=False,
            )
            if prove.returncode != 0:
                raise ProvingError(f"Groth16 proving failed:\n{prove.stderr}")

            proof = json.loads(proof_path.read_text())
            public_signals = json.loads(public_path.read_text())
            return SnarkProof(proof=proof, public_signals=public_signals)


class SnarkVerifier:
    """
    Verifies a SnarkProof against the circuit's Groth16 verification key.

    Usage:
        verifier = SnarkVerifier()
        is_valid = verifier.verify(proof)
    """

    def __init__(self, vkey_path: Path = DEFAULT_VKEY):
        self.vkey_path = Path(vkey_path)

    def verify(self, proof: SnarkProof) -> bool:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            proof_path = tmp_dir / "proof.json"
            public_path = tmp_dir / "public.json"
            proof_path.write_text(json.dumps(proof.proof))
            public_path.write_text(json.dumps(proof.public_signals))

            result = subprocess.run(
                ["node", str(_SNARKJS_CLI), "groth16", "verify",
                 str(self.vkey_path), str(public_path), str(proof_path)],
                capture_output=True, text=True, cwd=str(_PROJECT_ROOT),
            )
            return result.returncode == 0 and "OK!" in result.stdout
