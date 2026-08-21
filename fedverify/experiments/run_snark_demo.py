"""
fedverify/experiments/run_snark_demo.py

End-to-end demo of the Phase A Groth16 GradientStep proof:

  1. HONEST case: a client runs one real SGD step on a committed batch,
     builds a witness for the actual resulting weights, and produces a
     Groth16 proof. The proof is expected to verify.

  2. MALICIOUS case: a client claims a forged post-training weight update
     (simulating the FedVerify README's 50x gradient-scaling attack) while
     still trying to bind it to the same committed batch/initial weights.
     Because the circuit independently recomputes the honest SGD step from
     the private witness and constrains the result to equal the *claimed*
     commitment, no satisfying witness exists -- proof generation itself
     fails, before any verifier is even involved.

Run: python -m fedverify.experiments.run_snark_demo
"""

import time

import numpy as np

from fedverify.security.gradient_step_ref import Weights
from fedverify.security.snark_prover import (
    SnarkProver,
    SnarkVerifier,
    WitnessGenerationError,
)
from fedverify.security.witness_builder import build_instance
from fedverify.security.circuit_params import IN, HID, OUT, BATCH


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


def main():
    prover = SnarkProver()
    verifier = SnarkVerifier()

    print("=" * 70)
    print("PHASE A DEMO -- Groth16 proof of one honest quantized SGD step")
    print("=" * 70)

    # ---------------- Honest case ----------------
    L1W, L1B, L2W, L2B, x_batch, y_batch, lr = _random_instance(seed=0)
    honest = build_instance(L1W, L1B, L2W, L2B, x_batch, y_batch, lr)

    print("\n[Honest client]")
    print(f"  batchRoot = {honest.batch_root}")
    print(f"  w0Commit  = {honest.w0_commit}")
    print(f"  w1Commit  = {honest.w1_commit}")

    t0 = time.time()
    proof = prover.generate_proof(honest.input_json)
    t1 = time.time()
    print(f"  Proof generated in {t1 - t0:.2f}s "
          f"({len(proof.public_signals)} public signals)")

    ok = verifier.verify(proof)
    t2 = time.time()
    print(f"  Verification: {'ACCEPTED' if ok else 'REJECTED'} "
          f"({t2 - t1:.3f}s)")
    assert ok, "Honest proof should verify!"

    # ---------------- Malicious case ----------------
    print("\n[Malicious client -- claims a 50x-scaled gradient update]")
    L1W2, L1B2, L2W2, L2B2, x2, y2, lr2 = _random_instance(seed=1)

    honest_ref = build_instance(L1W2, L1B2, L2W2, L2B2, x2, y2, lr2)
    honest_w1 = honest_ref.weights_after
    honest_w0 = honest_ref.weights_before

    # Forge a "50x scaled gradient" update: delta = w1 - w0, scale it 50x,
    # apply to w0 -- this is what MaliciousClient does in attackers.py,
    # just expressed at the fixed-point weight level.
    def scale_delta(before: Weights, after: Weights, factor: int) -> Weights:
        def sd(b_row, a_row):
            return b_row + factor * (a_row - b_row)

        return Weights(
            L1W=[[sd(before.L1W[i][h], after.L1W[i][h]) for h in range(HID)] for i in range(IN)],
            L1B=[sd(before.L1B[h], after.L1B[h]) for h in range(HID)],
            L2W=[[sd(before.L2W[h][o], after.L2W[h][o]) for o in range(OUT)] for h in range(HID)],
            L2B=[sd(before.L2B[o], after.L2B[o]) for o in range(OUT)],
        )

    forged_w1 = scale_delta(honest_w0, honest_w1, factor=50)

    malicious = build_instance(
        L1W2, L1B2, L2W2, L2B2, x2, y2, lr2,
        forged_weights_after=forged_w1,
    )
    print(f"  batchRoot = {malicious.batch_root}  (same committed batch)")
    print(f"  w0Commit  = {malicious.w0_commit}  (same committed initial weights)")
    print(f"  w1Commit  = {malicious.w1_commit}  (forged: honest gradient x50)")

    try:
        prover.generate_proof(malicious.input_json)
        print("  UNEXPECTED: proof generation succeeded for a forged claim!")
        raise SystemExit(1)
    except WitnessGenerationError:
        print("  Witness generation FAILED -- circuit constraints unsatisfiable.")
        print("  REJECTED before a proof could even be constructed.")

    print("\n" + "=" * 70)
    print("PHASE A DEMO COMPLETE: honest proof accepted, forged claim rejected.")
    print("=" * 70)


if __name__ == "__main__":
    main()
