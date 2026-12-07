"""
fedverify/experiments/run_gas_benchmark.py

Benchmark 4 (FedVerify 2.0 blueprint, Sec. V.4): real EVM gas accounting
for every state-changing FedVerifyJudge operation, measured against a real
EVM (py-evm, via web3's EthereumTesterProvider -- see
fedverify/contracts/onchain_bridge.py), not estimated.

Also converts the measured gas figures into rough operating-cost estimates
under two fee regimes:
  - Ethereum L1 at a stated gwei price and ETH/USD rate
  - An L2 rollup (Arbitrum/Optimism-style) at a much lower L2 execution gas
    price PLUS a flat per-tx L1 calldata-posting fee estimate

Both conversions are pure arithmetic on the REAL measured gas numbers --
the gwei/USD/L1-calldata-fee inputs are explicitly labeled assumptions
(not measured), so a reader can substitute their own prices without
re-running anything.

Run: python -m fedverify.experiments.run_gas_benchmark
"""

import json
from pathlib import Path

from fedverify.contracts.onchain_bridge import OnChainBridge
from fedverify.contracts.parameter_merkle import build_layer_merkle_tree, get_parameter_proof

import torch

RESULTS_DIR = Path(__file__).parents[2] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Labeled assumptions for cost conversion -- NOT measured, purely illustrative.
L1_GWEI = 25.0
L2_EXEC_GWEI = 0.1
L2_L1_DATA_FEE_USD = 0.02  # flat per-tx L1 calldata-posting estimate for a small tx
ETH_USD = 3000.0


def _usd(gas: int, gwei: float) -> float:
    eth = gas * gwei * 1e-9
    return eth * ETH_USD


def main():
    bridge = OnChainBridge()
    judge_addr, verifier_addr = bridge.deploy()
    print(f"Deployed FedVerifyJudge at {judge_addr}, Groth16Verifier at {verifier_addr}")

    deployer = bridge.accounts[0]
    client_a = bridge.accounts[1]
    client_b = bridge.accounts[2]

    bridge.register_client(client_a)
    bridge.register_client(client_b)

    bridge.submit_update(
        client=client_a,
        proof_hash=b"\x11" * 32,
        spectral_score_scaled=int(1.0 * 1e18),
        weight_hash=b"\x22" * 32,
        merkle_proof=[],
    )

    # Real Groth16 on-chain verification, if the circuit's trusted setup
    # has produced a real proof this session (see run_sumcheck_benchmark.py
    # / fedverify/security/circuits/README.md's one-time setup) -- reported
    # honestly as unavailable rather than faked if not.
    groth16_gas_row = None
    try:
        from fedverify.security.snark_prover import SnarkProver, SnarkVerifier
        from fedverify.security.witness_builder import build_instance
        from fedverify.security.circuit_params import IN, HID, OUT, BATCH
        import numpy as np

        rng = np.random.default_rng(7)
        L1W = rng.uniform(-1, 1, (IN, HID))
        L1B = rng.uniform(-0.5, 0.5, (HID,))
        L2W = rng.uniform(-1, 1, (HID, OUT))
        L2B = rng.uniform(-0.5, 0.5, (OUT,))
        x_batch = rng.uniform(-1, 1, (BATCH, IN))
        y_batch = rng.uniform(-1, 1, (BATCH, OUT))
        lr = 0.05
        from fedverify.security.groth16_calldata import proof_to_calldata

        instance = build_instance(L1W, L1B, L2W, L2B, x_batch, y_batch, lr)
        snark_proof = SnarkProver().generate_proof(instance.input_json)
        assert SnarkVerifier().verify(snark_proof)

        pA, pB, pC, pub = proof_to_calldata(snark_proof)

        bridge.submit_update_with_snark_proof(
            client=client_b, pA=pA, pB=pB, pC=pC, pub_signals=pub,
            spectral_score_scaled=int(1.0 * 1e18), weight_hash=b"\x33" * 32,
        )
        groth16_gas_row = bridge.gas_report.rows[-1]
        print(f"Real Groth16 on-chain verification succeeded: {groth16_gas_row}")
    except Exception as e:
        print(f"Groth16 on-chain measurement SKIPPED (circuit not built/available yet): {e}")

    # Parameter-granular Merkle proof verification at several tree depths.
    for depth in [4, 8, 12, 16]:
        n = 2 ** depth
        t = torch.randn(n)
        tree = build_layer_merkle_tree(f"synthetic_d{depth}", t)
        proof = get_parameter_proof(tree, index=n // 3)
        ok = bridge.verify_parameter_proof_onchain(
            tree.root, proof["index"], proof["leaf"], proof["path"],
            label=f"verifyParameterProof(depth={depth})",
        )
        assert ok, f"parameter proof failed to verify on-chain at depth {depth}"

    bridge.commit_model(
        aggregator=deployer, merkle_root=b"\x44" * 32,
        accuracy_scaled=int(0.96 * 1e18), num_clients=2,
    )

    bridge.slash_client(aggregator=deployer, client=client_b, reason="test_slash")

    bridge.gas_report.print_table()

    rows = []
    for label, gas, latency in bridge.gas_report.rows:
        rows.append({
            "operation": label,
            "gas_used": gas,
            "latency_s": round(latency, 4),
            "l1_cost_usd": round(_usd(gas, L1_GWEI), 4),
            "l2_cost_usd": round(_usd(gas, L2_EXEC_GWEI) + L2_L1_DATA_FEE_USD, 4),
        })

    out = {
        "assumptions": {
            "l1_gwei": L1_GWEI, "l2_exec_gwei": L2_EXEC_GWEI,
            "l2_l1_data_fee_usd_per_tx": L2_L1_DATA_FEE_USD, "eth_usd": ETH_USD,
        },
        "operations": rows,
        "groth16_onchain_available": groth16_gas_row is not None,
    }
    out_path = RESULTS_DIR / "gas_report.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nResults written to {out_path}")

    md_lines = [
        "# EVM Gas & Cost Report\n",
        f"Assumptions: L1 {L1_GWEI} gwei, L2 {L2_EXEC_GWEI} gwei + ${L2_L1_DATA_FEE_USD} L1 data/tx, ETH=${ETH_USD:.0f}\n",
        "| Operation | Gas Used | L1 Cost (USD) | L2 Cost (USD) |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(f"| {r['operation']} | {r['gas_used']:,} | ${r['l1_cost_usd']:.4f} | ${r['l2_cost_usd']:.4f} |")
    (RESULTS_DIR / "gas_report.md").write_text("\n".join(md_lines) + "\n")
    print(f"Markdown table written to {RESULTS_DIR / 'gas_report.md'}")


if __name__ == "__main__":
    main()
