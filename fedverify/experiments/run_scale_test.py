"""
fedverify/experiments/run_scale_test.py

Phase 2 (B4) -- Scale test. All prior FedVerify experiments used 5
clients; this runs the same FEMNIST + label-flip + SpectralFilter setup
at a larger client count (default 20, ~15% malicious) to check that:

  1. The pipeline (partitioner, server, spectral filter, baseline
     aggregators) runs correctly with more clients -- no hard-coded
     assumptions on num_clients==5.
  2. SpectralFilter's median+k*MAD threshold and detection behavior at
     N=20 (vs N=5) -- MAD-based thresholds can behave differently as N
     grows, so this is worth checking empirically rather than assuming.

Compares SpectralFilter against Krum/TrimmedMean/Bulyan at this larger
scale too, since Byzantine-robust bounds (e.g. Bulyan's n >= 4f+3) are
easier to satisfy meaningfully with more clients.

Run from the project root:
    python -m fedverify.experiments.run_scale_test
"""

import torch

from fedverify.core import FederatedClient
from fedverify.core.attackers import MaliciousClient, pairwise_flip
from fedverify.core.server import weighted_fedavg
from fedverify.data.femnist import FEMNISTPartitioner
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter
from fedverify.security.baseline_aggregators import (
    KrumAggregator,
    TrimmedMeanAggregator,
    BulyanAggregator,
)

CONFIG = {
    "num_clients"        : 20,
    "num_malicious"      : 3,   # ~15%
    "writers_per_client"  : 30,  # keep total samples/runtime reasonable at N=20
    "global_rounds"      : 5,
    "local_epochs"       : 1,
    "lr"                 : 0.01,
    "hidden_dim"         : 64,
    "dropout"            : 0.2,
    "batch_size"         : 64,
    "scale_factor"       : 1.0,
    "spectral_k"         : 2.0,
    "femnist_seed"       : 42,
}


def make_global_model(device):
    return MLPModel(input_dim=784, hidden_dim=CONFIG["hidden_dim"], output_dim=10,
                     dropout=CONFIG["dropout"], device=device)


def build_clients(client_loaders, global_model, malicious_ids):
    clients = []
    for i, loader in enumerate(client_loaders):
        m = global_model.clone()
        if i in malicious_ids:
            clients.append(MaliciousClient(
                client_id=i, dataloader=loader, fed_model=m,
                flip_fn=pairwise_flip, scale_factor=CONFIG["scale_factor"],
            ))
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=m))
    return clients


def run_scenario(name, aggregation_fn, client_loaders, eval_loader, malicious_ids, device):
    print("\n" + "#" * 65)
    print(f"  SCALE TEST -- {name}  (N={CONFIG['num_clients']}, malicious={sorted(malicious_ids)})")
    print("#" * 65)

    global_model = make_global_model(device)
    clients = build_clients(client_loaders, global_model, malicious_ids)

    history = []
    detection_counts = {mid: 0 for mid in malicious_ids}
    global_weights = global_model.get_weights()

    for round_num in range(1, CONFIG["global_rounds"] + 1):
        gw = global_model.get_weights()
        # Base FederatedClient.train() doesn't accept round_num -- only
        # MaliciousClient does (for attack_start_round support).
        updates = [
            c.train(gw, CONFIG["local_epochs"], CONFIG["lr"], round_num)
            if isinstance(c, MaliciousClient)
            else c.train(gw, CONFIG["local_epochs"], CONFIG["lr"])
            for c in clients
        ]
        aggregated = aggregation_fn(updates, global_model)
        global_model.set_weights(aggregated)
        eval_metrics = global_model.evaluate(eval_loader)
        history.append({"round": round_num, "eval": eval_metrics})
        print(f"  Round {round_num}: accuracy={eval_metrics.get('accuracy', 0.0):.4f}")

        if hasattr(aggregation_fn, "last_flagged_ids"):
            for mid in malicious_ids:
                if mid in aggregation_fn.last_flagged_ids:
                    detection_counts[mid] += 1
        elif hasattr(aggregation_fn, "last_selected_ids"):
            # Krum/Bulyan: "detected" == NOT among the selected/kept clients
            for mid in malicious_ids:
                if mid not in aggregation_fn.last_selected_ids:
                    detection_counts[mid] += 1

    return history, detection_counts


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")

    partitioner = FEMNISTPartitioner(
        num_clients=CONFIG["num_clients"],
        writers_per_client=CONFIG["writers_per_client"],
        data_dir="./data", seed=CONFIG["femnist_seed"],
    )
    client_loaders, eval_loader = partitioner.partition(batch_size=CONFIG["batch_size"])

    malicious_ids = set(range(CONFIG["num_malicious"]))  # clients 0..k-1 are malicious
    f = CONFIG["num_malicious"]

    scenarios = {
        "plain_fedavg": weighted_fedavg,
        "spectral": SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=CONFIG["spectral_k"]),
        "krum": KrumAggregator(num_byzantine=f),
        "trimmed_mean": TrimmedMeanAggregator(num_byzantine=f),
        "bulyan": BulyanAggregator(num_byzantine=f),
    }

    results = {}
    for name, agg_fn in scenarios.items():
        history, detection_counts = run_scenario(name, agg_fn, client_loaders, eval_loader, malicious_ids, device)
        results[name] = (history[-1]["eval"]["accuracy"], detection_counts)

    print("\n" + "=" * 70)
    print(f"  SCALE TEST SUMMARY -- N={CONFIG['num_clients']}, "
          f"{CONFIG['num_malicious']} malicious ({sorted(malicious_ids)})")
    print("=" * 70)
    print(f"  {'Aggregator':<16} {'Final Acc':>10} {'Detection (rounds flagged / total)':>36}")
    print("  " + "-" * 66)
    for name, (acc, det) in results.items():
        det_str = ", ".join(f"c{mid}:{cnt}/{CONFIG['global_rounds']}" for mid, cnt in det.items())
        print(f"  {name:<16} {acc:>10.4f}   {det_str}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
