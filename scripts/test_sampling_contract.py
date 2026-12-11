#!/usr/bin/env python3
"""
test_sampling_contract.py -- functional tests for FedVerifyJudge's proof of
sampling (submitUpdateSampled / drawAudit / respondToAudit /
slashUnansweredAudit) on an in-process EVM, using a REAL Groth16 proof from
the GradientStep circuit.

Needs node + snarkjs (npm install at the repo root) and the built circuit in
fedverify/security/circuits/build/.

Run from the project root:
    python scripts/test_sampling_contract.py
"""

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from fedverify.contracts.onchain_bridge import OnChainBridge  # noqa: E402
from fedverify.security.circuit_params import BATCH, HID, IN, OUT  # noqa: E402
from fedverify.security.groth16_calldata import proof_to_calldata  # noqa: E402
from fedverify.security.snark_prover import SnarkProver  # noqa: E402
from fedverify.security.witness_builder import build_instance  # noqa: E402

FAILURES = []


def check(name: str, cond: bool, detail: str = ""):
    print(f"  {'PASS' if cond else 'FAIL'}: {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def expect_revert(name: str, fn, reason: str):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 -- web3 raises ContractLogicError
        msg = str(exc)
        check(name, reason in msg, f"reverted: {reason!r}" if reason in msg else f"wrong revert: {msg[:160]}")
        return
    check(name, False, "did not revert")


def real_proof():
    rng = np.random.default_rng(100)
    inst = build_instance(
        rng.uniform(-1, 1, (IN, HID)), rng.uniform(-0.5, 0.5, (HID,)),
        rng.uniform(-1, 1, (HID, OUT)), rng.uniform(-0.5, 0.5, (OUT,)),
        rng.uniform(-1, 1, (BATCH, IN)), rng.uniform(-1, 1, (BATCH, OUT)), 0.05,
    )
    return proof_to_calldata(SnarkProver().generate_proof(inst.input_json))


def main():
    print("Generating a real Groth16 proof (GradientStep circuit)...")
    pA, pB, pC, pub = real_proof()
    pub = [int(v) for v in pub]

    bridge = OnChainBridge()
    bridge.deploy()
    w3 = bridge.w3
    agg, honest, cheater, replayer, merkle_client, keeper = bridge.accounts[:6]
    stake = w3.to_wei(1, "ether")
    for c in (honest, cheater, replayer, merkle_client):
        bridge.register_client(c, stake_wei=stake)
    score = int(1.0 * 1e18)
    wh = hashlib.sha256(b"weights").digest()

    # Forged statement: same start model, but a w1Commit the client cannot prove.
    forged = list(pub)
    forged[2] = (pub[2] + 1)

    print("\n[1] Setup guards")
    expect_revert("sampled submission closed until the round's w0Commit is set",
                  lambda: bridge.submit_update_sampled(honest, pub, score, wh),
                  "round model commit not set")
    expect_revert("only the aggregator can set the round's w0Commit",
                  lambda: bridge.set_round_model_commit(honest, pub[1]), "caller is not aggregator")
    expect_revert("only the aggregator can change audit params",
                  lambda: bridge.set_audit_params(honest, 10000, 5), "caller is not aggregator")
    expect_revert("audit probability above 100% rejected",
                  lambda: bridge.set_audit_params(agg, 10001, 5), "probability above 100%")
    bridge.set_round_model_commit(agg, pub[1])
    bridge.set_audit_params(agg, 10000, 5)  # audit everything for the deterministic cases
    round0 = bridge.current_round()

    print("\n[2] Statement binding")
    wrong_w0 = list(pub)
    wrong_w0[1] = pub[1] + 1
    expect_revert("statement that does not start from the round's model rejected",
                  lambda: bridge.submit_update_sampled(honest, wrong_w0, score, wh),
                  "statement not from current model")

    print("\n[3] Honest client: committed, audited, answers with the real proof")
    bridge.submit_update_sampled(honest, pub, score, wh)
    expect_revert("draw in the randomness block itself rejected",
                  lambda: bridge.draw_audit(keeper, round0, honest), "randomness block not mined yet")
    bridge.mine_blocks(1)
    d = bridge.draw_audit(keeper, round0, honest)
    check("p=100% selects the honest client", d["selected"], f"seed {d['seed'][:18]}...")
    expect_revert("audit cannot be drawn twice",
                  lambda: bridge.draw_audit(keeper, round0, honest), "audit already drawn")
    tampered_pA = [pA[0] ^ 1, pA[1]]
    expect_revert("tampered proof does not answer the audit",
                  lambda: bridge.respond_to_audit(honest, round0, tampered_pA, pB, pC, pub), "invalid SNARK proof")
    bridge.respond_to_audit(honest, round0, pA, pB, pC, pub)
    c = bridge.get_sampled_commitment(round0, honest)
    check("valid proof resolves the audit", c["selected"] and c["resolved"])
    expect_revert("answered audit cannot be slashed",
                  lambda: bridge.slash_unanswered_audit(keeper, round0, honest), "no open audit")
    check("honest client keeps its stake", bridge.client_stake(honest) == stake)

    print("\n[4] Replay: another client re-commits the proven statement")
    expect_revert("already-used statement rejected",
                  lambda: bridge.submit_update_sampled(replayer, pub, score, wh), "statement already used")

    print("\n[5] Cheater: commits a statement it cannot prove")
    bridge.submit_update_sampled(cheater, forged, score, wh)
    expect_revert("second sampled commit in the same round rejected",
                  lambda: bridge.submit_update_sampled(cheater, [forged[0] + 1] + forged[1:], score, wh),
                  "already committed this round")
    bridge.mine_blocks(1)
    check("cheater selected", bridge.draw_audit(keeper, round0, cheater)["selected"])
    expect_revert("real proof of a DIFFERENT statement does not answer the audit",
                  lambda: bridge.respond_to_audit(cheater, round0, pA, pB, pC, pub), "not the committed statement")
    expect_revert("valid proof cannot be paired with the forged signals",
                  lambda: bridge.respond_to_audit(cheater, round0, pA, pB, pC, forged), "invalid SNARK proof")
    expect_revert("slash before the deadline rejected",
                  lambda: bridge.slash_unanswered_audit(keeper, round0, cheater), "deadline not reached")
    bridge.mine_blocks(6)
    expect_revert("answer after the deadline rejected",
                  lambda: bridge.respond_to_audit(cheater, round0, pA, pB, pC, forged), "deadline passed")
    agg_before = w3.eth.get_balance(agg)
    bridge.slash_unanswered_audit(keeper, round0, cheater)
    check("cheater's whole stake slashed", bridge.client_stake(cheater) == 0)
    check("stake goes to the aggregator", w3.eth.get_balance(agg) - agg_before == stake)
    check("slashed cheater is inactive", not bridge.is_client_active(cheater))
    expect_revert("slashed cheater cannot submit again",
                  lambda: bridge.submit_update_sampled(cheater, [pub[0] + 7] + pub[1:], score, wh),
                  "client is slashed")

    print("\n[6] Mixing paths: a client that already submitted cannot add a sampled commit")
    bridge.submit_update(merkle_client, hashlib.sha256(b"p").digest(), score, wh)
    expect_revert("sampled commit on top of an existing submission rejected",
                  lambda: bridge.submit_update_sampled(merkle_client, [pub[0] + 3] + pub[1:], score, wh),
                  "already submitted this round")

    print("\n[7] p=0: never audited; stale draw (>256 blocks) audits by default")
    bridge.commit_model(agg, hashlib.sha256(b"m1").digest(), int(0.9e18), 3)
    round1 = bridge.current_round()
    bridge.set_round_model_commit(agg, pub[1])
    bridge.set_audit_params(agg, 0, 5)
    s1 = [pub[0] + 11] + pub[1:]
    bridge.submit_update_sampled(replayer, s1, score, wh)
    bridge.mine_blocks(1)
    check("p=0 does not select", not bridge.draw_audit(keeper, round1, replayer)["selected"])
    expect_revert("unselected commitment cannot be slashed",
                  lambda: bridge.slash_unanswered_audit(keeper, round1, replayer), "no open audit")
    s2 = [pub[0] + 12] + pub[1:]
    bridge.submit_update_sampled(honest, s2, score, wh)
    bridge.mine_blocks(300)
    check("stale draw selects even at p=0", bridge.draw_audit(keeper, round1, honest)["selected"])

    print("\n[8] Selection rate at p=20% (seed recomputed off-chain from the real blockhash)")
    bridge.commit_model(agg, hashlib.sha256(b"m2").digest(), int(0.9e18), 3)
    round2 = bridge.current_round()
    bridge.set_round_model_commit(agg, pub[1])
    bridge.set_audit_params(agg, 2000, 5)
    bridge.submit_update_sampled(replayer, [pub[0] + 21] + pub[1:], score, wh)
    bridge.mine_blocks(1)
    # The seed is keccak(blockhash, client, round); sweep the client field
    # off-chain with the real blockhash to check the rate matches 20%.
    from eth_abi.packed import encode_packed
    from web3 import Web3
    bh = w3.eth.get_block(bridge.get_sampled_commitment(round2, replayer)["submit_block"] + 1)["hash"]
    hits = 0
    n = 5000
    for i in range(n):
        addr = Web3.to_checksum_address(i.to_bytes(20, "big"))
        seed = Web3.keccak(encode_packed(["bytes32", "address", "uint256"], [bh, addr, round2]))
        hits += int.from_bytes(seed, "big") % 10000 < 2000
    check("empirical audit rate ~20%", abs(hits / n - 0.2) < 0.03, f"{hits}/{n} = {hits / n:.3f}")
    d = bridge.draw_audit(keeper, round2, replayer)
    seed = Web3.keccak(encode_packed(["bytes32", "address", "uint256"], [bh, replayer, round2]))
    check("on-chain draw matches the off-chain recomputation",
          d["selected"] == (int.from_bytes(seed, "big") % 10000 < 2000) and d["seed"] == "0x" + seed.hex())

    # Reference point: proving every update on-chain instead of sampling.
    bridge.submit_update_with_snark_proof(merkle_client, pA, pB, pC, pub, score, wh)

    print("\nGas (real EVM receipts):")
    seen = set()
    for label, gas, _ in bridge.gas_report.rows:
        key = label.split(" (")[0]
        if key in seen or key.startswith("Deploy") or key.startswith("registerClient"):
            continue
        seen.add(key)
        print(f"  {key:<32} {gas:>9,}")
    g = {label.split(" (")[0]: gas for label, gas, _ in bridge.gas_report.rows}
    for p in (0.05, 0.2, 1.0):
        sampled = g["submitUpdateSampled"] + g["drawAudit"] + p * g["respondToAudit"]
        print(f"  expected per update at p={p:<4}: sampled {sampled:>9,.0f}  vs  always-prove "
              f"{g['submitUpdateWithSnarkProof']:>9,}")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("ALL PROOF-OF-SAMPLING TESTS PASSED")


if __name__ == "__main__":
    main()
