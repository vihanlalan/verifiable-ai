"""
fedverify/experiments/run_onchain_demo.py

Phase 4 -- Real on-chain deployment and interaction demo.

Deploys FedVerifyJudge and the exported Groth16Verifier (GradientStepVerifier)
to an in-process test EVM chain (real transactions, real gas, real EVM
execution -- not a mock), then:

  1. Generates a REAL Groth16 proof from Phase A's GradientStep circuit and
     calls Groth16Verifier.verifyProof() ON-CHAIN with it -- confirms the
     Solidity verifier that snarkjs exported actually accepts a genuine
     proof as a real transaction, not just via the Python/snarkjs CLI path
     already validated in run_snark_demo.py.
  2. Tampers with the proof and calls verifyProof() again on-chain --
     confirms on-chain rejection.
  3. Exercises FedVerifyJudge's full existing lifecycle on-chain: client
     registration + stake, submitUpdate, commitModel (BMLP), slashClient.
  4. Calls FedVerifyJudge.submitUpdateWithSnarkProof() -- the fully
     on-chain path, where the judge contract itself calls Groth16Verifier
     as part of the submission transaction, both with the real proof
     (succeeds) and the tampered one (reverts, no state written).
  5. Prints a full gas-cost + latency report across every operation.

Run from the project root:
    python -m fedverify.experiments.run_onchain_demo
"""

import hashlib

import numpy as np
from web3 import Web3

from fedverify.contracts.onchain_bridge import OnChainBridge
from fedverify.security.circuit_params import BATCH, HID, IN, OUT
from fedverify.security.groth16_calldata import proof_to_calldata
from fedverify.security.snark_prover import SnarkProver
from fedverify.security.witness_builder import build_instance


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
    print("=" * 70)
    print("PHASE 4 DEMO -- real on-chain deployment (web3.py + py-evm)")
    print("=" * 70)

    bridge = OnChainBridge()
    print(f"\n  Test chain accounts: {len(bridge.accounts)} available")

    judge_addr, verifier_addr = bridge.deploy()
    print(f"  FedVerifyJudge deployed at   : {judge_addr}")
    print(f"  Groth16Verifier deployed at  : {verifier_addr}")

    # ---------------- 1. Real proof, on-chain verification ----------------
    print("\n[1/5] Generating a real Groth16 proof and verifying it ON-CHAIN...")
    L1W, L1B, L2W, L2B, x, y, lr = _random_instance(seed=100)
    instance = build_instance(L1W, L1B, L2W, L2B, x, y, lr)
    prover = SnarkProver()
    proof = prover.generate_proof(instance.input_json)

    pA, pB, pC, pub_signals = proof_to_calldata(proof)
    ok = bridge.verify_groth16_proof(pA, pB, pC, pub_signals, label="verifyProof (HONEST proof)")
    print(f"  On-chain result: {'ACCEPTED' if ok else 'REJECTED'}")
    assert ok, "Honest proof should be accepted on-chain!"

    # ---------------- 2. Tampered proof, on-chain rejection ----------------
    print("\n[2/5] Tampering with the proof and re-verifying ON-CHAIN...")
    tampered_pA = [pA[0] ^ 1, pA[1]]  # flip one bit of the first proof element
    ok_tampered = bridge.verify_groth16_proof(
        tampered_pA, pB, pC, pub_signals, label="verifyProof (TAMPERED proof)"
    )
    print(f"  On-chain result: {'ACCEPTED' if ok_tampered else 'REJECTED'}")
    assert not ok_tampered, "Tampered proof should be rejected on-chain!"

    # ---------------- 3. FedVerifyJudge lifecycle ----------------
    print("\n[3/5] Exercising FedVerifyJudge's on-chain client lifecycle...")
    aggregator = bridge.accounts[0]  # contract deployer == aggregator
    clients = bridge.accounts[1:4]

    for c in clients:
        bridge.register_client(c, stake_wei=Web3.to_wei(0.1, "ether"))
        print(f"  Registered client {c[:10]}... active={bridge.is_client_active(c)}")

    for i, c in enumerate(clients):
        proof_hash = hashlib.sha256(f"proof-{i}".encode()).digest()
        weight_hash = hashlib.sha256(f"weights-{i}".encode()).digest()
        spectral_score = int(1.5e18) if i != 0 else int(9.0e18)  # client 0 looks anomalous
        bridge.submit_update(c, proof_hash, spectral_score, weight_hash)

    merkle_root = hashlib.sha256(b"round-1-model").digest()
    bridge.commit_model(aggregator, merkle_root, accuracy_scaled=int(0.97 * 1e18), num_clients=len(clients))
    print(f"  Model lineage length: {bridge.get_model_history_length()}")

    bridge.slash_client(aggregator, clients[0], "spectral_threshold_exceeded")
    print(f"  Client {clients[0][:10]}... active after slash: {bridge.is_client_active(clients[0])}")
    assert not bridge.is_client_active(clients[0]), "Slashed client should no longer be active!"

    # ---------------- 4. Fully on-chain SNARK-gated submission ----------------
    print("\n[4/5] submitUpdateWithSnarkProof -- gated by a REAL on-chain pairing check...")
    honest_client = clients[1]
    weight_hash = hashlib.sha256(b"weights-onchain-proof").digest()
    receipt = bridge.submit_update_with_snark_proof(
        honest_client, pA, pB, pC, pub_signals,
        spectral_score_scaled=int(1.2e18), weight_hash=weight_hash,
        label="submitUpdateWithSnarkProof (HONEST proof)",
    )
    print(f"  Honest submission: status={'SUCCESS' if receipt.status == 1 else 'REVERTED'}")
    assert receipt.status == 1, "Honest on-chain-proof submission should succeed!"

    print("  Attempting the same call with the TAMPERED proof (expect on-chain revert)...")
    try:
        bridge.submit_update_with_snark_proof(
            honest_client, tampered_pA, pB, pC, pub_signals,
            spectral_score_scaled=int(1.2e18), weight_hash=weight_hash,
            label="submitUpdateWithSnarkProof (TAMPERED proof, reverts)",
        )
        print("  UNEXPECTED: tampered-proof submission succeeded!")
        raise SystemExit(1)
    except Exception as e:
        print(f"  Reverted as expected: {type(e).__name__}")

    # ---------------- 5. Report ----------------
    print("\n[5/5] Final report:")
    bridge.gas_report.print_table()

    print("PHASE 4 DEMO COMPLETE: on-chain deployment, real proof verification,")
    print("and the full client lifecycle all executed as real transactions.")
    print("=" * 70)


if __name__ == "__main__":
    main()
