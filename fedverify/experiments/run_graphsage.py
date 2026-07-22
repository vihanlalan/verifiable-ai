"""
fedverify/experiments/run_graphsage.py

Phase 1 Validation -- Experiment 1
Model   : GraphSAGE
Dataset : ogbn-arxiv (OGB)
Task    : Node Classification

Run from the project root:
    python -m fedverify.experiments.run_graphsage
"""

import torch
from torch_geometric.loader import NeighborLoader
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator

from fedverify.core import FederatedClient, FederatedServer, DataPartitioner
from fedverify.models import GraphSAGEModel

# ----------------------------------------------
# Configuration
# ----------------------------------------------
CONFIG = {
    "num_clients"    : 5,
    "global_rounds"  : 10,
    "local_epochs"   : 2,
    "lr"             : 0.01,
    "hidden_dim"     : 256,
    "num_layers"     : 3,
    "dropout"        : 0.5,
    "batch_size"     : 1024,
    "num_neighbors"  : [15, 10, 5],
    "dirichlet_alpha": 0.5,
    "checkpoint_dir" : "./checkpoints/graphsage",
}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")

    # -- Load Data --
    print("  Loading ogbn-arxiv...")
    dataset   = PygNodePropPredDataset(name="ogbn-arxiv", root="./data")
    data      = dataset[0].to(device)
    split_idx = dataset.get_idx_split()
    evaluator = Evaluator(name="ogbn-arxiv")

    # -- Partition Training Nodes --
    partitioner  = DataPartitioner(
        num_clients = CONFIG["num_clients"],
        strategy    = "dirichlet",
        alpha       = CONFIG["dirichlet_alpha"],
    )
    client_node_sets = partitioner.partition_indices(
        indices = split_idx["train"],
        labels  = data.y.cpu(),
    )

    # -- Build Global Model --
    global_model = GraphSAGEModel(
        in_channels     = data.x.shape[1],
        hidden_channels = CONFIG["hidden_dim"],
        out_channels    = dataset.num_classes,
        num_layers      = CONFIG["num_layers"],
        dropout         = CONFIG["dropout"],
        device          = device,
        full_data       = data,
        split_idx       = split_idx,
        evaluator       = evaluator,
        num_neighbors   = CONFIG["num_neighbors"],
        batch_size      = CONFIG["batch_size"],
    )

    # -- Build Clients --
    # Each client gets a NeighborLoader scoped to their node partition
    clients = []
    for i, node_idx in enumerate(client_node_sets):
        loader = NeighborLoader(
            data,
            num_neighbors = CONFIG["num_neighbors"],
            batch_size    = CONFIG["batch_size"],
            input_nodes   = node_idx,
            shuffle       = True,
        )
        # Each client gets its own clone of the global model
        client_model = global_model.clone()
        clients.append(FederatedClient(
            client_id  = i,
            dataloader = loader,
            fed_model  = client_model,
        ))

    # -- Build Eval Loader --
    # Server uses this for global model evaluation each round
    eval_loader = NeighborLoader(
        data,
        num_neighbors = [-1],
        batch_size    = CONFIG["batch_size"] * 4,
        input_nodes   = torch.arange(data.num_nodes),
        shuffle       = False,
    )

    # -- Run Federation --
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

    server.save_history("./checkpoints/graphsage/history.json")

    best = max(history, key=lambda x: x["eval"]["accuracy"])
    print(f"\n  Best Val Accuracy : {best['eval']['val_acc']:.4f}")
    print(f"  Best Test Accuracy: {best['eval']['test_acc']:.4f}")
    print(f"\n  ogbn-arxiv GraphSAGE baseline (leaderboard): 0.7150")
    print(f"  https://ogb.stanford.edu/docs/leader_nodeprop/#ogbn-arxiv\n")


if __name__ == "__main__":
    main()