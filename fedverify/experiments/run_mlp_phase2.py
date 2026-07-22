"""
fedverify/experiments/run_mlp_phase2.py

Phase 2 Validation -- Three-Scenario Comparison on MNIST

Runs the same federated harness in three configurations to demonstrate:
  A) Baseline             : 5 honest clients, standard FedAvg
  B) Under Attack          : 4 honest + 1 malicious, standard FedAvg
  C) With Spectral Defense : 4 honest + 1 malicious, SpectralFilter ? FedAvg

The experiment proves:
  - (B) shows the vulnerability of naive FedAvg to poisoning
  - (C) shows the spectral filter restoring accuracy by catching the attacker

Run from the project root:
    python -m fedverify.experiments.run_mlp_phase2
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from fedverify.core import FederatedClient, FederatedServer, DataPartitioner
from fedverify.core.attackers import MaliciousClient, pairwise_flip
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter
from fedverify.core.server import weighted_fedavg

# ----------------------------------------------
# Configuration
# ----------------------------------------------
CONFIG = {
    "num_clients"    : 5,
    "global_rounds"  : 10,
    "local_epochs"   : 2,
    "lr"             : 0.01,
    "hidden_dim"     : 128,
    "dropout"        : 0.2,
    "batch_size"     : 64,
    "dirichlet_alpha": 0.5,
    "malicious_id"   : 4,           # which client is the attacker
    "scale_factor"   : 1.0,         # attack amplification (1.0 = no scaling)
    "spectral_k"     : 2.0,         # spectral filter sensitivity
}


def load_data():
    """Loads MNIST and partitions it across clients."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST("./data", train=True,  download=True, transform=transform)
    test_dataset  = datasets.MNIST("./data", train=False, download=True, transform=transform)

    labels = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])

    partitioner = DataPartitioner(
        num_clients = CONFIG["num_clients"],
        strategy    = "dirichlet",
        alpha       = CONFIG["dirichlet_alpha"],
    )
    client_loaders, _ = partitioner.partition(
        dataset    = train_dataset,
        labels     = labels,
        batch_size = CONFIG["batch_size"],
    )

    eval_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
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


def run_scenario_a(client_loaders, eval_loader, device):
    """Scenario A: Baseline -- all honest clients."""
    print("\n" + "#" * 65)
    print("  SCENARIO A -- Baseline (5 honest clients, standard FedAvg)")
    print("#" * 65)

    global_model = make_global_model(device)
    clients = []
    for i, loader in enumerate(client_loaders):
        client_model = global_model.clone()
        clients.append(FederatedClient(
            client_id  = i,
            dataloader = loader,
            fed_model  = client_model,
        ))

    server = FederatedServer(
        global_model    = global_model,
        clients         = clients,
        eval_dataloader = eval_loader,
        checkpoint_dir  = "./checkpoints/mlp_phase2/scenario_a",
    )

    history = server.run(
        global_rounds = CONFIG["global_rounds"],
        local_epochs  = CONFIG["local_epochs"],
        lr            = CONFIG["lr"],
    )
    return history


def run_scenario_b(client_loaders, eval_loader, device):
    """Scenario B: Under Attack -- 4 honest + 1 malicious, no defense."""
    print("\n" + "#" * 65)
    print("  SCENARIO B -- Under Attack (1 malicious, NO defense)")
    print("#" * 65)

    global_model = make_global_model(device)
    mal_id = CONFIG["malicious_id"]
    clients = []

    for i, loader in enumerate(client_loaders):
        client_model = global_model.clone()
        if i == mal_id:
            # This client is the adversary
            clients.append(MaliciousClient(
                client_id    = i,
                dataloader   = loader,
                fed_model    = client_model,
                flip_fn      = pairwise_flip,
                scale_factor = CONFIG["scale_factor"],
            ))
            print(f"  WARN Client {i} is MALICIOUS (label-flip attack)")
        else:
            clients.append(FederatedClient(
                client_id  = i,
                dataloader = loader,
                fed_model  = client_model,
            ))

    server = FederatedServer(
        global_model    = global_model,
        clients         = clients,
        eval_dataloader = eval_loader,
        checkpoint_dir  = "./checkpoints/mlp_phase2/scenario_b",
    )

    history = server.run(
        global_rounds = CONFIG["global_rounds"],
        local_epochs  = CONFIG["local_epochs"],
        lr            = CONFIG["lr"],
    )
    return history


def run_scenario_c(client_loaders, eval_loader, device):
    """Scenario C: Attack + Defense -- SpectralFilter catches the malicious client."""
    print("\n" + "#" * 65)
    print("  SCENARIO C -- Attack + Spectral Defense")
    print("#" * 65)

    global_model = make_global_model(device)
    mal_id = CONFIG["malicious_id"]
    clients = []

    for i, loader in enumerate(client_loaders):
        client_model = global_model.clone()
        if i == mal_id:
            clients.append(MaliciousClient(
                client_id    = i,
                dataloader   = loader,
                fed_model    = client_model,
                flip_fn      = pairwise_flip,
                scale_factor = CONFIG["scale_factor"],
            ))
            print(f"  WARN Client {i} is MALICIOUS (label-flip attack)")
        else:
            clients.append(FederatedClient(
                client_id  = i,
                dataloader = loader,
                fed_model  = client_model,
            ))

    # Inject the spectral filter -- one-line change from Scenario B
    spectral_fn = SpectralFilter(
        base_aggregation_fn = weighted_fedavg,
        sensitivity         = CONFIG["spectral_k"],
    )

    server = FederatedServer(
        global_model    = global_model,
        clients         = clients,
        eval_dataloader = eval_loader,
        aggregation_fn  = spectral_fn,   # ? the defense
        checkpoint_dir  = "./checkpoints/mlp_phase2/scenario_c",
    )

    history = server.run(
        global_rounds = CONFIG["global_rounds"],
        local_epochs  = CONFIG["local_epochs"],
        lr            = CONFIG["lr"],
    )
    return history


def print_comparison(hist_a, hist_b, hist_c):
    """Prints a final comparison table across all three scenarios."""
    best_a = max(hist_a, key=lambda x: x["eval"]["accuracy"])
    best_b = max(hist_b, key=lambda x: x["eval"]["accuracy"])
    best_c = max(hist_c, key=lambda x: x["eval"]["accuracy"])

    final_a = hist_a[-1]["eval"]["accuracy"]
    final_b = hist_b[-1]["eval"]["accuracy"]
    final_c = hist_c[-1]["eval"]["accuracy"]

    print("\n" + "=" * 65)
    print("  PHASE 2 VALIDATION -- RESULTS COMPARISON")
    print("=" * 65)
    print(f"  {'Scenario':<35} {'Best Acc':<12} {'Final Acc':<12}")
    print("  " + "-" * 59)
    print(f"  {'A -- Baseline (all honest)':<35} {best_a['eval']['accuracy']:<12.4f} {final_a:<12.4f}")
    print(f"  {'B -- Under Attack (no defense)':<35} {best_b['eval']['accuracy']:<12.4f} {final_b:<12.4f}")
    print(f"  {'C -- Attack + Spectral Defense':<35} {best_c['eval']['accuracy']:<12.4f} {final_c:<12.4f}")
    print("  " + "-" * 59)

    # Compute degradation
    degradation_b = final_a - final_b
    recovery_c    = final_c - final_b

    print(f"\n  Attack impact (A?B)   : {degradation_b:+.4f} accuracy")
    print(f"  Defense recovery (B?C): {recovery_c:+.4f} accuracy")

    if final_c >= 0.94:
        print("\n  OK PHASE 2 VALIDATED -- Spectral filter successfully neutralized the attack")
    else:
        print("\n  WARN Defense partially effective -- consider tuning sensitivity parameter")

    print("=" * 65 + "\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")
    print("  Loading MNIST...")

    client_loaders, eval_loader = load_data()

    # Run all three scenarios
    hist_a = run_scenario_a(client_loaders, eval_loader, device)
    hist_b = run_scenario_b(client_loaders, eval_loader, device)
    hist_c = run_scenario_c(client_loaders, eval_loader, device)

    # Print final comparison
    print_comparison(hist_a, hist_b, hist_c)


if __name__ == "__main__":
    main()
