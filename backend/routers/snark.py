"""Live Groth16 proof generation / verification, driving the real
snarkjs/circom toolchain (fedverify/security/snark_prover.py) -- not a
mock. A "prove" call here is the same subprocess pipeline run_snark_demo.py
exercises, just wrapped for the browser.
"""

import time

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fedverify.security.circuit_params import BATCH, HID, IN, OUT
from fedverify.security.gradient_step_ref import Weights
from fedverify.security.snark_prover import (
    DEFAULT_VKEY,
    DEFAULT_WASM,
    DEFAULT_ZKEY,
    SnarkProver,
    SnarkVerifier,
    WitnessGenerationError,
)
from fedverify.security.witness_builder import build_instance

from backend.state import state

router = APIRouter(prefix="/api/snark", tags=["snark"])

_prover = None
_verifier = None
_last_proof = {"proof": None, "public_signals": None}


def _get_snark_toolchain():
    global _prover, _verifier
    missing = [p for p in (DEFAULT_WASM, DEFAULT_ZKEY, DEFAULT_VKEY) if not p.exists()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=(
                "Groth16 circuit artifacts are not built yet "
                f"(missing: {', '.join(str(p) for p in missing)}). "
                "See fedverify/security/circuits/README.md for the one-time circom/snarkjs setup."
            ),
        )
    if _prover is None:
        _prover = SnarkProver()
    if _verifier is None:
        _verifier = SnarkVerifier()
    return _prover, _verifier


def _random_instance(seed: int):
    rng = np.random.default_rng(seed)
    L1W = rng.uniform(-1.0, 1.0, size=(IN, HID))
    L1B = rng.uniform(-0.5, 0.5, size=(HID,))
    L2W = rng.uniform(-1.0, 1.0, size=(HID, OUT))
    L2B = rng.uniform(-0.5, 0.5, size=(OUT,))
    x_batch = rng.uniform(-1.0, 1.0, size=(BATCH, IN))
    y_batch = rng.uniform(-1.0, 1.0, size=(BATCH, OUT))
    lr = 0.05
    return L1W, L1B, L2W, L2B, x_batch, y_batch, lr


class ProveRequest(BaseModel):
    seed: int = 1
    honest: bool = True
    scale_factor: float = 50.0  # forged-claim multiplier when honest=False


class ProveResponse(BaseModel):
    accepted: bool
    stage: str  # "witness" | "proof" | "verify"
    witness_time_s: float
    proof_time_s: float | None = None
    verify_time_s: float | None = None
    public_signals: list[str] | None = None
    proof_snippet: dict | None = None
    message: str
    constraint_count: int = 91074


@router.post("/prove", response_model=ProveResponse)
def prove(req: ProveRequest):
    L1W, L1B, L2W, L2B, x, y, lr = _random_instance(req.seed)

    forged = None
    if not req.honest:
        instance = build_instance(L1W, L1B, L2W, L2B, x, y, lr)
        honest_w1 = instance.weights_after
        forged = Weights(
            L1W=[[int(v * req.scale_factor) for v in row] for row in honest_w1.L1W],
            L1B=[int(v * req.scale_factor) for v in honest_w1.L1B],
            L2W=[[int(v * req.scale_factor) for v in row] for row in honest_w1.L2W],
            L2B=[int(v * req.scale_factor) for v in honest_w1.L2B],
        )

    t0 = time.time()
    instance = build_instance(L1W, L1B, L2W, L2B, x, y, lr, forged_weights_after=forged)
    witness_time = time.time() - t0

    prover, verifier = _get_snark_toolchain()

    try:
        t0 = time.time()
        proof = prover.generate_proof(instance.input_json)
        proof_time = time.time() - t0
    except WitnessGenerationError as exc:
        return ProveResponse(
            accepted=False,
            stage="witness",
            witness_time_s=witness_time,
            message=(
                "Witness generation FAILED: the claimed post-training weights "
                "do not satisfy the circuit's constraints. This is a stronger "
                "rejection than a failed verification -- the forged claim "
                "never becomes a provable statement in the first place."
                f"\n\n{str(exc)[:400]}"
            ),
        )

    t0 = time.time()
    ok = verifier.verify(proof)
    verify_time = time.time() - t0

    _last_proof["proof"] = proof.proof
    _last_proof["public_signals"] = proof.public_signals
    state["last_snark_proof"] = proof
    state["last_public_signals"] = proof.public_signals

    return ProveResponse(
        accepted=ok,
        stage="verify",
        witness_time_s=witness_time,
        proof_time_s=proof_time,
        verify_time_s=verify_time,
        public_signals=proof.public_signals,
        proof_snippet={"pi_a": proof.proof["pi_a"], "protocol": proof.proof.get("protocol")},
        message="Proof generated and verified successfully." if ok else "Proof generated but FAILED verification.",
    )


@router.get("/last-proof")
def last_proof():
    return _last_proof


@router.get("/circuit-info")
def circuit_info():
    return {
        "IN": IN, "HID": HID, "OUT": OUT, "BATCH": BATCH,
        "constraint_count": 91074,
        "proving_system": "Groth16",
        "hash": "Poseidon",
        "notes": (
            "PLONK was benchmarked on this exact circuit and did not "
            "complete setup in 3+ hours; Groth16 setup on the same "
            "r1cs/ptau finished in 23.6s. See "
            "fedverify/security/circuits/README.md."
        ),
    }


# ---------------------------------------------------------------------------
# Tier-1 side-by-side: fast Tensor-SumCheck vs deep Groth16, three scenarios
# ---------------------------------------------------------------------------
#
# The two systems prove DIFFERENT-sized statements on purpose, and the UI says
# so: Groth16 can only prove the tiny compiled 8->4->2 circuit (a new size
# needs a new circuit + trusted setup), while Tensor-SumCheck runs on a
# realistic 64x32 dense layer with no setup. At the circuit's own 4x2 layer
# the rank bound cannot bind (rank <= 2 < B=4 always), so a forged update
# would trivially pass there -- that is the documented "rank bound scope"
# limitation, and demoing on the wider layer is what makes the bound bite.

from fedverify.security.tensor_sumcheck import (  # noqa: E402
    TensorSumCheckProver,
    TensorSumCheckVerifier,
    effective_rank,
)

_FAST_M, _FAST_K, _FAST_B = 64, 32, 4
SCENARIOS = {"honest", "forged", "poisoned"}


def _fast_layer_transition(scenario: str, seed: int):
    """One real SGD step of a 64->32 linear layer (squared loss) on a
    declared batch of B=4, or -- for 'forged' -- an invented update that
    never came from training."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.2, size=(_FAST_M, _FAST_K))
    x = rng.normal(0, 1.0, size=(_FAST_B, _FAST_M))
    labels = rng.integers(0, _FAST_K, size=_FAST_B)
    if scenario == "poisoned":
        labels = (labels + 7) % _FAST_K  # the client lies about its labels...
    y = np.eye(_FAST_K)[labels]
    lr = 0.05

    if scenario == "forged":
        # ...versus a client that skips training and makes numbers up.
        W_after = W + rng.normal(0, 0.05, size=W.shape)
    else:
        delta = (x @ W - y) / _FAST_B          # ...but does the math honestly.
        grad = x.T @ delta                     # rank <= B by construction
        W_after = W - lr * grad
    return W, W_after, lr


def _run_fast_check(scenario: str, seed: int):
    W_before, W_after, lr = _fast_layer_transition(scenario, seed)
    prover, verifier = TensorSumCheckProver(), TensorSumCheckVerifier()

    t0 = time.perf_counter()
    proof = prover.prove(W_before, W_after, lr=lr, claimed_batch_size=_FAST_B)
    t1 = time.perf_counter()
    rounds_ok = verifier.verify_rounds(proof)
    t2 = time.perf_counter()
    opening_ok = verifier.verify_opening(proof)
    binding_ok = verifier.verify_against_weights(proof, W_before, W_after, lr)
    t3 = time.perf_counter()

    observed_rank = effective_rank((W_before - W_after) / lr)
    accepted = bool(rounds_ok and opening_ok and binding_ok)
    if accepted:
        reason = (
            f"The update's structure matches a real training step over the "
            f"declared {_FAST_B} samples (observed rank {observed_rank} <= {_FAST_B})."
        )
    elif observed_rank > _FAST_B:
        reason = (
            f"Rank check failed: the update has rank {observed_rank}, but a real "
            f"step over {_FAST_B} declared samples can have rank at most {_FAST_B}. "
            "These numbers could not have come from training."
        )
    else:
        reason = "The proof transcript did not match the submitted weights."

    return {
        "accepted": accepted,
        "reason": reason,
        "layer_shape": [_FAST_M, _FAST_K],
        "claimed_batch_size": _FAST_B,
        "observed_rank": observed_rank,
        "num_rounds": proof.num_rounds,
        "checks": {"rounds": bool(rounds_ok), "opening": bool(opening_ok), "weights_binding": bool(binding_ok)},
        "prover_time_s": t1 - t0,
        "round_check_time_s": t2 - t1,
        "opening_check_time_s": t3 - t2,
        "trusted_setup": False,
        "zero_knowledge": False,
    }


def _run_deep_check(scenario: str, seed: int):
    L1W, L1B, L2W, L2B, x, y, lr = _random_instance(seed)
    forged = None
    if scenario == "poisoned":
        y = -np.tanh(x[:, :OUT])  # sign-flipped labels, as in run_snark_data_poisoning_demo
    elif scenario == "forged":
        honest = build_instance(L1W, L1B, L2W, L2B, x, y, lr).weights_after
        forged = Weights(
            L1W=[[int(v * 50) for v in row] for row in honest.L1W],
            L1B=[int(v * 50) for v in honest.L1B],
            L2W=[[int(v * 50) for v in row] for row in honest.L2W],
            L2B=[int(v * 50) for v in honest.L2B],
        )

    prover, verifier = _get_snark_toolchain()
    instance = build_instance(L1W, L1B, L2W, L2B, x, y, lr, forged_weights_after=forged)
    t0 = time.perf_counter()
    try:
        proof = prover.generate_proof(instance.input_json)
    except WitnessGenerationError:
        return {
            "accepted": False,
            "reason": (
                "The claimed new weights do not follow from the training step, so "
                "no proof can even be produced (witness generation failed)."
            ),
            "prover_time_s": time.perf_counter() - t0,
            "verify_time_s": None,
            "constraint_count": 91074,
            "trusted_setup": True,
            "zero_knowledge": True,
        }
    prove_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ok = verifier.verify(proof)
    verify_s = time.perf_counter() - t0

    state["last_snark_proof"] = proof
    state["last_public_signals"] = proof.public_signals
    return {
        "accepted": bool(ok),
        "reason": (
            "Every one of the 91,074 arithmetic constraints of the training step checks out."
            if ok else "Proof was produced but failed verification."
        ),
        "prover_time_s": prove_s,
        "verify_time_s": verify_s,
        "constraint_count": 91074,
        "trusted_setup": True,
        "zero_knowledge": True,
    }


class CompareRequest(BaseModel):
    scenario: str = "honest"
    run_groth16: bool = True
    seed: int = 1


@router.post("/compare")
def compare(req: CompareRequest):
    if req.scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {req.scenario}")
    return {
        "scenario": req.scenario,
        "fast": _run_fast_check(req.scenario, req.seed),
        "deep": _run_deep_check(req.scenario, req.seed) if req.run_groth16 else None,
    }
