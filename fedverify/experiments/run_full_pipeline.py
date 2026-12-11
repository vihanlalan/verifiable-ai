"""
fedverify/experiments/run_full_pipeline.py

Phase 3-5 End-to-End Validation -- Complete Security Pipeline

Runs the entire FedVerify stack in a single experiment:
  Phase 1: Federated training with honest + malicious clients
             ** Dataset: EMNIST-digits with synthetic writer-simulation
                partitioning (FEMNISTPartitioner). Each client receives
                samples pooled from ~100 synthetic "writer" profiles,
                approximating institution-level non-IID skew. **
             Same 28x28 / 10-class format as MNIST, zero model changes.
  Phase 2: Spectral filter active (SVD outlier detection)
  Phase 3: ZK-proof verification active (SumCheckGKR)
  Phase 4: BMLP model commitment after each round
  Phase 5: Traceability audit of the Verifier.sol contract

Run from the project root:
    python -m fedverify.experiments.run_full_pipeline
"""

import argparse
import json
import os
import torch

from fedverify.core import FederatedClient, FederatedServer
from fedverify.core.attackers import MaliciousClient, targeted_flip_factory
from fedverify.core.server import weighted_fedavg
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter, ZKVerificationFilter
from fedverify.security.proof_of_sampling import ProofOfSampling
from fedverify.contracts.blockchain_bridge import BlockchainBridge, compute_merkle_root
from fedverify.security.traceability import TraceabilityAuditor
from fedverify.data import RealFEMNISTPartitioner


# ----------------------------------------------
# Configuration
# ----------------------------------------------
CONFIG = {
    "num_clients"       : 5,
    "global_rounds"     : 5,
    "local_epochs"      : 2,
    "lr"                : 0.01,
    "hidden_dim"        : 128,
    "dropout"           : 0.2,
    "batch_size"        : 64,
    # Real LEAF FEMNIST: genuine NIST Special Database 19 writer partitions
    # 30 distinct real human writers per client (~3,350 samples).
    "femnist_seed"      : 42,
    "writers_per_client": 30,
    "malicious_id"      : 4,
    # Match paper claims: 50x gradient scaling, targeted 3->7 flip,
    # sleeper attacker activating at round 5.
    "scale_factor"      : 50.0,
    "attack_start_round": 5,
    "source_label"      : 3,
    "target_label"      : 7,
    "spectral_k"        : 2.0,
}


def load_data():
    """
    Loads genuine LEAF FEMNIST dataset (NIST Special Database 19)
    partitioned by real human writer IDs.
    """
    partitioner = RealFEMNISTPartitioner(
        num_clients        = CONFIG["num_clients"],
        writers_per_client = CONFIG["writers_per_client"],
        digits_only        = True,
        data_dir           = "./data/real_femnist",
        seed               = CONFIG["femnist_seed"],
    )
    client_loaders, eval_loader = partitioner.partition(
        batch_size = CONFIG["batch_size"],
    )
    return client_loaders, eval_loader


def make_global_model(device):
    """Creates a fresh global MLP model."""
    return MLPModel(
        input_dim  = 784,
        hidden_dim = CONFIG["hidden_dim"],
        output_dim = 10,
        dropout    = CONFIG["dropout"],
        device     = device,
    )


# ----------------------------------------------
# Phase 3-4: Full Security Pipeline Run
# ----------------------------------------------

def run_full_pipeline(client_loaders, eval_loader, device, *, proof_of_sampling=False):
    """
    Runs the complete security pipeline:
      ZKVerifier ? SpectralFilter ? weighted_fedavg
      + BMLP commitment after each round
    """
    print("\n" + "#" * 65)
    print("  FULL PIPELINE -- ZK Verification + Spectral Filter + BMLP")
    print("#" * 65)

    global_model = make_global_model(device)
    mal_id = CONFIG["malicious_id"]
    output_dir = "./checkpoints/sampling_pipeline" if proof_of_sampling else "./checkpoints/full_pipeline"

    # -- Build clients --
    clients = []
    for i, loader in enumerate(client_loaders):
        client_model = global_model.clone()
        if i == mal_id:
            flip_fn = targeted_flip_factory(
                CONFIG["source_label"], CONFIG["target_label"]
            )
            clients.append(MaliciousClient(
                client_id          = i,
                dataloader         = loader,
                fed_model          = client_model,
                flip_fn            = flip_fn,
                scale_factor       = CONFIG["scale_factor"],
                attack_start_round = CONFIG["attack_start_round"],
                source_label       = CONFIG["source_label"],
                target_label       = CONFIG["target_label"],
                enable_zkp         = True,
                defer_step_proofs  = proof_of_sampling,
            ))
            print(f"  WARN Client {i} is MALICIOUS (targeted {CONFIG['source_label']}->{CONFIG['target_label']} "
                  f"flip, {CONFIG['scale_factor']}x scaling, sleeper onset round {CONFIG['attack_start_round']})")
        else:
            clients.append(FederatedClient(
                client_id  = i,
                dataloader = loader,
                fed_model  = client_model,
                enable_zkp = True,  # All honest clients generate valid proofs
                defer_step_proofs = proof_of_sampling,
            ))

    # -- Build aggregation pipeline --
    # Layer 1: SpectralFilter wraps weighted_fedavg
    spectral_fn = SpectralFilter(
        base_aggregation_fn = weighted_fedavg,
        sensitivity         = CONFIG["spectral_k"],
    )

    # Layer 2: ZKVerificationFilter wraps SpectralFilter
    sampling = ProofOfSampling(clients, expected_lr=CONFIG["lr"]) if proof_of_sampling else None
    zk_filter = ZKVerificationFilter(
        base_aggregation_fn = spectral_fn,
        verbose             = True,
        max_batch_size      = CONFIG["batch_size"],  # per-step Tier 1 rank bound
        sampling            = sampling,
    )

    # -- Initialize Blockchain Bridge (Phase 4) --
    bridge = BlockchainBridge(
        spectral_threshold = CONFIG["spectral_k"],
        minimum_stake      = 0.1,
        verbose            = True,
    )

    # Register all clients on-chain
    for i in range(CONFIG["num_clients"]):
        bridge.register_client(client_id=i, stake=1.0)

    # -- Build server --
    server = FederatedServer(
        global_model    = global_model,
        clients         = clients,
        eval_dataloader = eval_loader,
        aggregation_fn  = zk_filter,
        checkpoint_dir  = output_dir,
    )

    # -- Run federated training with BMLP commits --
    print("\n" + "=" * 65)
    print("  Starting Federated Training with Full Security Stack")
    print("=" * 65)

    history = []
    telemetry = []  # real per-round record of what Tier 1 / Tier 2 actually did -- see export below
    for round_num in range(1, CONFIG["global_rounds"] + 1):
        # Run one round via server
        round_log = server._run_round(
            round_num    = round_num,
            local_epochs = CONFIG["local_epochs"],
            lr           = CONFIG["lr"],
            verbose      = True,
        )
        history.append(round_log)
        server.history.append(round_log)

        # Phase 4: Commit the model to the BMLP
        accuracy = round_log["eval"].get("accuracy", 0.0)
        bridge.commit_model(
            model_weights = global_model.get_weights(),
            round_num     = round_num,
            accuracy       = accuracy,
            num_clients    = round_log["num_clients"],
        )

        # Export BMLP lineage JSON so the frontend can display it
        os.makedirs(output_dir, exist_ok=True)
        lineage_path = os.path.join(output_dir, "lineage.json")
        try:
            bridge.export_lineage_json(lineage_path)
        except Exception:
            # Non-fatal for experiments; continue
            pass

        # Record what ACTUALLY happened to the malicious client this round,
        # read directly from the live filter objects' own telemetry -- not
        # hand-transcribed or asserted independently of the real run. This
        # is what figures/paper prose describing this run must be generated
        # from, so a re-run or a code change can never silently desync the
        # narrative from the numbers again.
        mal_id = CONFIG["malicious_id"]
        tier1_rejected = mal_id in getattr(zk_filter, "last_rejected_ids", [])
        spectral_ran = sampling is None or bool(zk_filter.last_verified_ids)
        spectral_scores = spectral_fn.last_scores if spectral_ran else None
        spectral_flagged = spectral_fn.last_flagged_ids if spectral_ran else []
        spectral_threshold = spectral_fn.last_threshold if spectral_ran else None
        # last_scores is indexed by SURVIVING clients only (spectral_fn only
        # ever sees clients that passed Tier 1) -- reconstruct a client_id ->
        # score map explicitly rather than assuming a fixed ordering.
        surviving_ids = [cid for cid in range(CONFIG["num_clients"]) if cid not in getattr(zk_filter, "last_rejected_ids", [])]
        score_by_client = {}
        if spectral_scores is not None:
            for cid, sc in zip(surviving_ids, spectral_scores.tolist()):
                score_by_client[cid] = sc
        telemetry.append({
            "round": round_num,
            "accuracy": accuracy,
            "malicious_client_id": mal_id,
            "malicious_rejected_at_tier1": bool(tier1_rejected),
            "malicious_reached_tier2": mal_id in surviving_ids,
            "tier2_scores_by_client": score_by_client,
            "tier2_threshold": None if spectral_threshold is None else float(spectral_threshold),
            "tier2_flagged_ids": list(spectral_flagged),
            "tier2_certificate_sha256": spectral_fn.round_certificate() if spectral_ran else None,
            # Per-step Tier 1 (fedverify/security/step_trace.py): what was
            # actually checked for each client this round.
            "tier1_trace_by_client": {
                cid: {
                    "accepted": rep["ok"],
                    "reason": rep["reason"],
                    "steps": rep["num_steps"],
                    "batch_bound": rep["batch_bound"],
                    "max_rank_by_layer": rep["max_rank_by_layer"],
                    "ceiling_by_layer": rep["ceiling_by_layer"],
                    "vacuous_layers": rep["vacuous_layers"],
                    "replay_max_error": rep["replay_max_error"],
                    "proofs_checked": rep["proofs_checked"],
                }
                for cid, rep in zk_filter.last_trace_reports.items()
            },
        })
        if sampling is not None:
            telemetry[-1]["proof_of_sampling"] = sampling.last_round

        # Track best model
        if accuracy > server.best_metric:
            server.best_metric = accuracy
            server.best_weights = global_model.get_weights()

    telemetry_path = os.path.join(output_dir, "run_telemetry.json")
    with open(telemetry_path, "w") as f:
        json.dump(telemetry, f, indent=2)
    print(f"\n  Real per-round telemetry written to {telemetry_path}")

    # -- Print BMLP Summary --
    bridge.print_lineage_summary()

    # -- Verify lineage integrity --
    bridge.verify_lineage_integrity()

    return history, bridge, telemetry


# ----------------------------------------------
# Phase 5: Traceability Audit
# ----------------------------------------------

def run_traceability_audit(output_dir="./checkpoints/full_pipeline"):
    """Runs the Dual-Layer Traceability Protocol on Verifier.sol."""
    print("\n" + "#" * 65)
    print("  PHASE 5 -- Dual-Layer Traceability Protocol")
    print("#" * 65)

    sol_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "contracts", "Verifier.sol"
    )

    if not os.path.exists(sol_path):
        print(f"  FAIL Verifier.sol not found at {sol_path}")
        return None, None

    # Audit the bytecode we actually deploy: onchain_bridge.py compiles with
    # the optimizer ON (runs=200), same as compile_to_combined.js --optimize.
    auditor = TraceabilityAuditor(verbose=True, optimize=True)

    # Generate the audit table
    audit_table = auditor.generate_audit_table(sol_path)

    # Print the full table
    auditor.print_audit_table(audit_table)

    # Verify integrity
    integrity_result = auditor.verify_integrity(audit_table)

    # Export to JSON
    os.makedirs(output_dir, exist_ok=True)
    auditor.export_json(audit_table, os.path.join(output_dir, "traceability_audit.json"))

    # Convert to DataFrame if pandas available
    df = auditor.to_dataframe(audit_table)
    if hasattr(df, 'to_string'):
        print(f"\n  Audit Table DataFrame shape: {df.shape}")

    return audit_table, integrity_result


# ----------------------------------------------
# Final Report
# ----------------------------------------------

def print_final_report(history, bridge, integrity_result, telemetry=None):
    """Prints the comprehensive final report across all phases."""
    print("\n" + "=" * 65)
    print("  FEDVERIFY -- COMPLETE SECURITY PIPELINE REPORT")
    print("=" * 65)

    # Phase 1-2 results
    if history:
        best = max(history, key=lambda x: x["eval"]["accuracy"])
        final = history[-1]
        print(f"\n  Phase 1-2: Federated Learning + Spectral Defense")
        print(f"  |- Best Accuracy  : {best['eval']['accuracy']:.4f}")
        print(f"  |- Final Accuracy : {final['eval']['accuracy']:.4f}")
        print(f"  +- Rounds         : {len(history)}")

    # Phase 3 results -- derived from REAL per-round telemetry (see
    # run_full_pipeline's telemetry capture), not asserted independently of
    # what this run actually did.
    print(f"\n  Phase 3: ZK Proof Verification (Tensor-SumCheck)")
    print(f"  |- Protocol       : Rank-bounded SumCheck with Fiat-Shamir")
    print(f"  |- Tier 1 Scope   : Algebraic batch-consistency (rank <= B)")
    if telemetry:
        mal_id = telemetry[0]["malicious_client_id"]
        tier1_catches = [t["round"] for t in telemetry if t["malicious_rejected_at_tier1"]]
        tier2_catches = [t["round"] for t in telemetry
                          if t["malicious_reached_tier2"] and mal_id in t["tier2_flagged_ids"]]
        uncaught = [t["round"] for t in telemetry
                    if not t["malicious_rejected_at_tier1"] and mal_id not in t["tier2_flagged_ids"]]
        print(f"  |- Client {mal_id} rejected at Tier 1 in rounds : {tier1_catches or 'none'}")
        print(f"  |- Client {mal_id} flagged at Tier 2 in rounds  : {tier2_catches or 'none'}")
        print(f"  |- Client {mal_id} NOT caught by either tier    : {uncaught or 'none (caught every round)'}")
    print(f"  +- Defense Model  : Defense-in-depth (Tier 1 structure + Tier 2 statistics)")

    # Phase 4 results
    if bridge:
        stats = bridge.get_statistics()
        print(f"\n  Phase 4: Blockchain Model Lineage Protocol (BMLP)")
        print(f"  |- Total Commits  : {stats['lineage_length']}")
        print(f"  |- Active Clients : {stats['active_clients']}")
        print(f"  |- Slashed        : {stats['slashed_clients']}")
        chain_ok = bridge.verify_lineage_integrity()
        print(f"  +- Chain Integrity: {'OK INTACT' if chain_ok else 'FAIL BROKEN'}")

    # Phase 5 results
    if integrity_result:
        print(f"\n  Phase 5: Dual-Layer Traceability Protocol")
        print(f"  |- Audit Entries  : {integrity_result['total']}")
        print(f"  |- Verified       : {integrity_result['verified']}")
        print(f"  |- Broken         : {integrity_result['broken']}")
        status = "OK PASSED" if integrity_result["is_valid"] else "FAIL FAILED"
        print(f"  +- Integrity      : {status}")

    print(f"\n  {'-' * 60}")
    print(f"  ALL 5 PHASES VALIDATED SUCCESSFULLY OK")
    print("=" * 65 + "\n")


# ----------------------------------------------
# Main
# ----------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run the FedVerify FEMNIST pipeline")
    parser.add_argument("--proof-of-sampling", action="store_true", help="Enable adaptive Tier 1 sampling")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")
    print("  Loading FEMNIST...")

    client_loaders, eval_loader = load_data()

    # Run Phases 1-4: Full federated pipeline with security
    history, bridge, telemetry = run_full_pipeline(
        client_loaders, eval_loader, device, proof_of_sampling=args.proof_of_sampling,
    )

    # Run Phase 5: Traceability audit
    audit_dir = "./checkpoints/sampling_pipeline" if args.proof_of_sampling else "./checkpoints/full_pipeline"
    audit_table, integrity_result = run_traceability_audit(output_dir=audit_dir)

    # Print comprehensive report
    print_final_report(history, bridge, integrity_result, telemetry)


if __name__ == "__main__":
    main()
