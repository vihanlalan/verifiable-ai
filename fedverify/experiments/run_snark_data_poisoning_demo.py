"""
fedverify/experiments/run_snark_data_poisoning_demo.py

Phase 2 (B1, proof-aware attacker) -- Demonstrates the precise boundary of
what the Phase-A SNARK does and doesn't defend against.

GradientStep (fedverify/security/circuits/gradient_step.circom) proves:
    "I correctly executed one SGD step on the batch committed to by
     batchRoot, transitioning honestly from w0Commit to w1Commit."

It does NOT prove:
    "The labels in that committed batch are truthful."

A client fully controls what it commits to batchRoot in the first place --
nothing stops it from committing to a batch with deliberately corrupted
labels (the same label-flip attack used elsewhere in FedVerify) and then
running the *honest* SGD step on that poisoned-but-self-consistent data.
The circuit has no way to distinguish this from a legitimate client: the
computation really was performed correctly, on the data that really was
committed. The resulting proof VERIFIES.

This is not a bug in the circuit -- it is the fundamental scope limit of
"verifiable computation" as opposed to "verifiable truthful data", and is
exactly why FedVerify still needs a statistical/behavioral layer
(SpectralFilter, Phase 2) even once gradient computation is cryptographically
guaranteed: the SNARK and the spectral filter defend against two different,
complementary threats.

Run from the project root:
    python -m fedverify.experiments.run_snark_data_poisoning_demo
"""

import numpy as np

from fedverify.security.circuit_params import IN, HID, OUT, BATCH
from fedverify.security.snark_prover import SnarkProver, SnarkVerifier
from fedverify.security.witness_builder import build_instance


def _random_weights(seed: int):
    rng = np.random.default_rng(seed)
    L1W = rng.uniform(-1.0, 1.0, size=(IN, HID))
    L1B = rng.uniform(-0.5, 0.5, size=(HID,))
    L2W = rng.uniform(-1.0, 1.0, size=(HID, OUT))
    L2B = rng.uniform(-0.5, 0.5, size=(OUT,))
    return L1W, L1B, L2W, L2B


def main():
    prover = SnarkProver()
    verifier = SnarkVerifier()

    rng = np.random.default_rng(7)
    L1W, L1B, L2W, L2B = _random_weights(seed=7)
    x_batch = rng.uniform(-1.0, 1.0, size=(BATCH, IN))

    # "Clean" labels: some plausible real-valued target the honest task
    # would produce (e.g. derived from the input via a fixed rule).
    y_clean = np.tanh(x_batch[:, :OUT])

    # "Poisoned" labels: deliberately corrupted (sign-flipped) targets --
    # this is the data the malicious client actually commits to. Nothing
    # about the circuit's statement depends on the labels being truthful,
    # only on the client having computed correctly *given* them.
    y_poisoned = -y_clean

    lr = 0.05

    print("=" * 72)
    print("PHASE 2 DEMO -- honest SNARK proof over a self-committed POISONED batch")
    print("=" * 72)

    instance = build_instance(L1W, L1B, L2W, L2B, x_batch, y_poisoned, lr)

    print(f"\n  batchRoot = {instance.batch_root}   (commits to the POISONED labels)")
    print(f"  w0Commit  = {instance.w0_commit}")
    print(f"  w1Commit  = {instance.w1_commit}   (honest SGD step on poisoned data)")

    print("\n  Generating proof (honest computation, poisoned data)...")
    proof = prover.generate_proof(instance.input_json)
    print("  Proof generated successfully -- witness satisfied the circuit.")

    ok = verifier.verify(proof)
    print(f"\n  Verification result: {'ACCEPTED' if ok else 'REJECTED'}")
    assert ok, "Expected this proof to verify -- the computation genuinely is honest."

    print("\n" + "-" * 72)
    print("  RESULT: the SNARK ACCEPTS a proof of honest computation over data the")
    print("  client itself chose to poison. This is expected and matches the")
    print("  circuit's actual statement (correct computation, not truthful data).")
    print("  Data-quality attacks like this remain the job of the statistical /")
    print("  behavioral layer (SpectralFilter) operating on the resulting weight")
    print("  update -- the two defenses are complementary, not redundant.")
    print("-" * 72)
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
