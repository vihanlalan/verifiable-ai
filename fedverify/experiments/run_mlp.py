"""
fedverify/experiments/run_mlp.py

Phase 1 Validation -- Experiment 2
Model   : MLP
Dataset : MNIST
Task    : Image Classification

This experiment uses the IDENTICAL FederatedClient and FederatedServer
as run_graphsage.py. Zero harness modifications.

If both experiments run successfully, Phase 1 is complete:
the harness is proven model-agnostic.

Run from the project root:
    python -m fedverify.experiments.run_mlp
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from fedverify.core import FederatedClient, FederatedServer, DataPartitioner
from fedverify.models import MLPModel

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
    "checkpoint_dir" : "./checkpoints/mlp",
}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")

    # -- Load Data --
    print("  Loading MNIST...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST("./data", train=True,  download=True, transform=transform)
    test_dataset  = datasets.MNIST("./data", train=False, download=True, transform=transform)

    # -- Partition Training Data --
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

    # -- Eval Loader --
    eval_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # -- Build Global Model --
    global_model = MLPModel(
        input_dim  = 784,
        hidden_dim = CONFIG["hidden_dim"],
        output_dim = 10,
        dropout    = CONFIG["dropout"],
        device     = device,
    )

    # -- Build Clients --
    # Exact same FederatedClient class as the GraphSAGE experiment
    clients = []
    for i, loader in enumerate(client_loaders):
        client_model = global_model.clone()
        clients.append(FederatedClient(
            client_id  = i,
            dataloader = loader,
            fed_model  = client_model,
        ))

    # -- Run Federation --
    # Exact same FederatedServer class as the GraphSAGE experiment
    server = FederatedServer(
        global_model    = global_model,
        clients         = clients,
        eval_dataloader = eval_loader,
        checkpoint_dir  = CONFIG["checkpoint_dir"],
    )

    history = server.run(
        global_rounds = CONFIG["global_rounds"],
        local_epochs  = CONFIG["local_epochs"],
        lr            = CONFIG["lr"],
    )

    server.save_history("./checkpoints/mlp/history.json")

    best = max(history, key=lambda x: x["eval"]["accuracy"])
    print(f"\n  Best Test Accuracy : {best['eval']['accuracy']:.4f}")
    print(f"\n  MNIST MLP centralized baseline: ~0.98")
    print(f"  Federated with non-IID data expected: ~0.95-0.97\n")


if __name__ == "__main__":
    main()