"""Live Groth16 proof generation / verification, driving the real
snarkjs/circom toolchain (fedverify/security/snark_prover.py) -- not a
mock. A "prove" call here is the same subprocess pipeline run_snark_demo.py
exercises, just wrapped for the browser.
"""

import time

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel

from fedverify.security.circuit_params import BATCH, HID, IN, OUT
from fedverify.security.gradient_step_ref import Weights
from fedverify.security.snark_prover import (
    SnarkProver,
    SnarkVerifier,
    WitnessGenerationError,
)
from fedverify.security.witness_builder import build_instance

from backend.state import state

router = APIRouter(prefix="/api/snark", tags=["snark"])

_prover = SnarkProver()
_verifier = SnarkVerifier()
_last_proof = {"proof": None, "public_signals": None}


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

    try:
        t0 = time.time()
        proof = _prover.generate_proof(instance.input_json)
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
    ok = _verifier.verify(proof)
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
