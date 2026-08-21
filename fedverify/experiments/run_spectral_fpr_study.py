"""
fedverify/experiments/run_spectral_fpr_study.py

Phase 2 (B3) -- Formal false-positive-rate study for SpectralFilter on
FEMNIST, addressing the README's honesty-gap note:

    "Formal false-positive rates on real non-IID (FEMNIST) have not been
    established. Honest but heterogeneous clients (writers with unusual
    digit distributions) can be flagged."

Runs an ALL-HONEST FEMNIST federation across multiple random writer
partitions (seeds), with the spectral filter active every round, and
records how often *honest* clients get flagged (false positives) as a
function of sensitivity `k`. No attacker is present in any run here --
every flag recorded is by definition a false positive.

Also runs one attacked configuration per seed (client 4 label-flipping)
to record the TRUE positive rate under the same partitions/sensitivities,
so a precision/recall-style table can be built.

Output: a CSV at ./results/spectral_fpr_study.csv with columns
    seed, k, num_clients, round, flagged_client_id, is_attacker

Run from the project root:
    python -m fedverify.experiments.run_spectral_fpr_study
"""

import csv
import os

import torch

from fedverify.core import FederatedClient
from fedverify.core.attackers import MaliciousClient, pairwise_flip
from fedverify.core.server import weighted_fedavg
from fedverify.data.femnist import FEMNISTPartitioner
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter

CONFIG = {
    "num_clients"        : 5,
    "writers_per_client"  : 40,   # smaller than the headline experiment for speed
    "global_rounds"      : 5,
    "local_epochs"       : 1,
    "lr"                 : 0.01,
    "hidden_dim"         : 64,
    "dropout"            : 0.2,
    "batch_size"         : 64,
    "malicious_id"       : 4,
    "scale_factor"       : 1.0,
    "seeds"              : [0, 1, 2, 3, 4],
    "sensitivities"      : [1.5, 2.0, 3.0],
    "output_csv"         : "./results/spectral_fpr_study.csv",
}


def make_global_model(device):
    return MLPModel(input_dim=784, hidden_dim=CONFIG["hidden_dim"], output_dim=10,
                     dropout=CONFIG["dropout"], device=device)


def run_condition(seed: int, k: float, attacked: bool, device):
    """Runs one (seed, sensitivity, attacked-or-not) condition, returns a
    list of (round, flagged_client_id, is_attacker) rows."""
    partitioner = FEMNISTPartitioner(
        num_clients=CONFIG["num_clients"],
        writers_per_client=CONFIG["writers_per_client"],
        data_dir="./data", seed=seed,
    )
    client_loaders, eval_loader = partitioner.partition(batch_size=CONFIG["batch_size"])

    global_model = make_global_model(device)
    mal_id = CONFIG["malicious_id"] if attacked else None

    clients = []
    for i, loader in enumerate(client_loaders):
        m = global_model.clone()
        if attacked and i == mal_id:
            clients.append(MaliciousClient(
                client_id=i, dataloader=loader, fed_model=m,
                flip_fn=pairwise_flip, scale_factor=CONFIG["scale_factor"],
            ))
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=m))

    spectral_fn = SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=k, verbose=False)

    rows = []
    for round_num in range(1, CONFIG["global_rounds"] + 1):
        global_weights = global_model.get_weights()
        # Base FederatedClient.train() doesn't accept round_num -- only
        # MaliciousClient does (for attack_start_round support).
        updates = [
            c.train(global_weights, CONFIG["local_epochs"], CONFIG["lr"], round_num)
            if isinstance(c, MaliciousClient)
            else c.train(global_weights, CONFIG["local_epochs"], CONFIG["lr"])
            for c in clients
        ]
        aggregated = spectral_fn(updates, global_model)
        global_model.set_weights(aggregated)
        global_model.evaluate(eval_loader)  # keeps parity with normal round cost; result unused here

        for flagged_id in spectral_fn.last_flagged_ids:
            rows.append((round_num, flagged_id, attacked and flagged_id == mal_id))

    return rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")

    os.makedirs(os.path.dirname(CONFIG["output_csv"]), exist_ok=True)

    all_rows = []
    for seed in CONFIG["seeds"]:
        for k in CONFIG["sensitivities"]:
            for attacked in (False, True):
                print(f"\n[seed={seed} k={k} attacked={attacked}] running...")
                rows = run_condition(seed, k, attacked, device)
                for round_num, flagged_id, is_attacker in rows:
                    all_rows.append({
                        "seed": seed, "k": k, "num_clients": CONFIG["num_clients"],
                        "attacked_run": attacked, "round": round_num,
                        "flagged_client_id": flagged_id, "is_attacker": is_attacker,
                    })
                print(f"  -> {len(rows)} flags recorded")

    with open(CONFIG["output_csv"], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "seed", "k", "num_clients", "attacked_run", "round",
            "flagged_client_id", "is_attacker",
        ])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows)} flag events to {CONFIG['output_csv']}")

    # Quick summary: FPR = false flags / (honest clients * rounds * honest-runs)
    for k in CONFIG["sensitivities"]:
        honest_run_rows = [r for r in all_rows if r["k"] == k and not r["attacked_run"]]
        total_honest_client_rounds = (
            len(CONFIG["seeds"]) * CONFIG["global_rounds"] * CONFIG["num_clients"]
        )
        fpr = len(honest_run_rows) / total_honest_client_rounds
        attacked_run_rows = [r for r in all_rows if r["k"] == k and r["attacked_run"]]
        tp = sum(1 for r in attacked_run_rows if r["is_attacker"])
        total_attacker_rounds = len(CONFIG["seeds"]) * CONFIG["global_rounds"]
        tpr = tp / total_attacker_rounds
        print(f"  k={k}: FPR={fpr:.3f}  TPR={tpr:.3f}")


if __name__ == "__main__":
    main()
