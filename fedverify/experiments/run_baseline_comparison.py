"""
fedverify/experiments/run_baseline_comparison.py

Phase 2 (B2) -- Compares SpectralFilter against three Byzantine-robust
aggregation baselines from the literature (Krum, Trimmed-Mean, Bulyan)
under the same label-flip attack used in run_mlp_phase2.py, on MNIST with
Dirichlet-partitioned clients.

This directly answers the reviewer question flagged in the Phase-A/B
planning: "why not just use Krum?" -- by putting the numbers side by side
instead of asserting SpectralFilter is sufficient.

Scenarios (all with 1 malicious client out of `num_clients`):
  plain_fedavg   -- no defense (attack succeeds, for reference)
  spectral       -- fedverify's SVD/MAD filter
  krum           -- single-selection Krum
  trimmed_mean   -- coordinate-wise trimmed mean
  bulyan         -- Krum-selection + trimmed mean

Run from the project root:
    python -m fedverify.experiments.run_baseline_comparison
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from fedverify.core import FederatedClient, FederatedServer, DataPartitioner
from fedverify.core.attackers import MaliciousClient, pairwise_flip
from fedverify.core.server import weighted_fedavg
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter
from fedverify.security.baseline_aggregators import (
    KrumAggregator,
    TrimmedMeanAggregator,
    BulyanAggregator,
)

CONFIG = {
    "num_clients"    : 7,
    "global_rounds"  : 8,
    "local_epochs"   : 2,
    "lr"             : 0.01,
    "hidden_dim"     : 128,
    "dropout"        : 0.2,
    "batch_size"     : 64,
    "dirichlet_alpha": 0.5,
    "malicious_id"   : 4,
    "scale_factor"   : 1.0,
    "spectral_k"     : 2.0,
    "num_byzantine"  : 1,   # f, assumed by Krum/TrimmedMean/Bulyan
}


def load_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    labels = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])

    partitioner = DataPartitioner(
        num_clients=CONFIG["num_clients"],
        strategy="dirichlet",
        alpha=CONFIG["dirichlet_alpha"],
    )
    client_loaders, _ = partitioner.partition(
        dataset=train_dataset, labels=labels, batch_size=CONFIG["batch_size"],
        drop_last=True,  # avoids a stray final batch of size 1 crashing BatchNorm1d
    )
    eval_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    return client_loaders, eval_loader


def make_global_model(device):
    return MLPModel(
        input_dim=784, hidden_dim=CONFIG["hidden_dim"], output_dim=10,
        dropout=CONFIG["dropout"], device=device,
    )


def build_clients(client_loaders, global_model):
    mal_id = CONFIG["malicious_id"]
    clients = []
    for i, loader in enumerate(client_loaders):
        client_model = global_model.clone()
        if i == mal_id:
            clients.append(MaliciousClient(
                client_id=i, dataloader=loader, fed_model=client_model,
                flip_fn=pairwise_flip, scale_factor=CONFIG["scale_factor"],
            ))
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=client_model))
    return clients


def run_scenario(name, aggregation_fn, client_loaders, eval_loader, device):
    print("\n" + "#" * 65)
    print(f"  SCENARIO -- {name}")
    print("#" * 65)

    global_model = make_global_model(device)
    clients = build_clients(client_loaders, global_model)

    server = FederatedServer(
        global_model=global_model,
        clients=clients,
        eval_dataloader=eval_loader,
        aggregation_fn=aggregation_fn,
        checkpoint_dir=f"./checkpoints/baseline_comparison/{name}",
    )
    return server.run(
        global_rounds=CONFIG["global_rounds"],
        local_epochs=CONFIG["local_epochs"],
        lr=CONFIG["lr"],
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")
    client_loaders, eval_loader = load_data()

    f = CONFIG["num_byzantine"]
    scenarios = {
        "plain_fedavg": weighted_fedavg,
        "spectral": SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=CONFIG["spectral_k"]),
        "krum": KrumAggregator(num_byzantine=f),
        "trimmed_mean": TrimmedMeanAggregator(num_byzantine=f),
        "bulyan": BulyanAggregator(num_byzantine=f),
    }

    results = {}
    for name, agg_fn in scenarios.items():
        history = run_scenario(name, agg_fn, client_loaders, eval_loader, device)
        results[name] = history[-1]["eval"]["accuracy"]

    print("\n" + "=" * 65)
    print("  BASELINE COMPARISON -- FINAL ACCURACY UNDER LABEL-FLIP ATTACK")
    print("=" * 65)
    print(f"  {'Aggregator':<20} {'Final Accuracy':>16}")
    print("  " + "-" * 38)
    for name, acc in results.items():
        print(f"  {name:<20} {acc:>16.4f}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
