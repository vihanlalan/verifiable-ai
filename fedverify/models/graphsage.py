"""
fedverify/models/graphsage.py

GraphSAGE implementation conforming to the FederatedModel interface.

Test case 1 for Phase 1 validation.
Dataset : ogbn-arxiv (OGB)
Task    : Node classification (40 classes)

Why GraphSAGE over GCN in federated settings:
  GCN requires the full graph Laplacian -- unavailable when clients
  only hold subgraphs. GraphSAGE samples and aggregates from local
  neighborhoods, making it naturally compatible with per-client
  subgraph training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import SAGEConv
from torch_geometric.loader import NeighborLoader
from typing import Any, Dict
import copy

from fedverify.core.model_registry import FederatedModel


# ------------------------------------------------------------------
# Network Architecture
# ------------------------------------------------------------------

class _GraphSAGENet(nn.Module):
    """
    Multi-layer GraphSAGE network.
    Internal class -- external code interacts through GraphSAGEModel.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.dropout    = dropout
        self.num_layers = num_layers
        self.convs      = nn.ModuleList()
        self.bns        = nn.ModuleList()

        # Input layer
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Output layer
        self.convs.append(SAGEConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)

    def inference(self, x_all, subgraph_loader, device):
        """Full-batch inference layer by layer. Used only at evaluation time."""
        for i, conv in enumerate(self.convs[:-1]):
            xs = []
            for batch in subgraph_loader:
                x      = x_all[batch.n_id].to(device)
                x      = conv(x, batch.edge_index.to(device))
                x      = self.bns[i](x[:batch.batch_size])
                x      = F.relu(x)
                xs.append(x.cpu())
            x_all = torch.cat(xs, dim=0)
        xs = []
        for batch in subgraph_loader:
            x = x_all[batch.n_id].to(device)
            x = self.convs[-1](x, batch.edge_index.to(device))
            xs.append(x[:batch.batch_size].cpu())
        return torch.cat(xs, dim=0)


# ------------------------------------------------------------------
# FederatedModel Implementation
# ------------------------------------------------------------------

class GraphSAGEModel(FederatedModel):
    """
    GraphSAGE wrapped in the FederatedModel interface.

    Plug this into FederatedClient and FederatedServer directly.
    The server and client never touch GraphSAGE-specific code.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int      = 3,
        dropout: float       = 0.5,
        device: torch.device = torch.device("cpu"),
        # Graph-specific inference parameters
        full_data=None,
        split_idx=None,
        evaluator=None,
        num_neighbors=None,
        batch_size: int = 1024,
    ):
        net = _GraphSAGENet(in_channels, hidden_channels, out_channels, num_layers, dropout)
        super().__init__(net, device)

        self.criterion    = nn.CrossEntropyLoss()
        self.full_data    = full_data       # Full graph data (for inference)
        self.split_idx    = split_idx       # OGB split indices
        self.evaluator    = evaluator       # OGB evaluator
        self.num_neighbors= num_neighbors or [15, 10, 5]
        self.batch_size   = batch_size

    def train_round(
        self,
        dataloader: Any,
        epochs: int,
        lr: float,
    ) -> Dict[str, torch.Tensor]:
        """
        Trains GraphSAGE on local subgraph data.

        dataloader: a NeighborLoader scoped to this client's node set.
        Returns updated state dict on CPU.
        """
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()

        for _ in range(epochs):
            for batch in dataloader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                out  = self.model(batch.x, batch.edge_index)[:batch.batch_size]
                y    = batch.y[:batch.batch_size].squeeze()
                loss = self.criterion(out, y)
                loss.backward()
                optimizer.step()

        return self.model.cpu().state_dict()

    def evaluate(self, dataloader: Any) -> Dict[str, float]:
        """
        Evaluates using OGB's official evaluator for ogbn-arxiv.
        Reports train/val/test accuracy consistently with the leaderboard.
        """
        self.model.to(self.device).eval()

        # Full-batch inference loader
        inference_loader = NeighborLoader(
            self.full_data,
            num_neighbors = [-1],
            batch_size    = self.batch_size * 4,
            input_nodes   = torch.arange(self.full_data.num_nodes),
            shuffle       = False,
        )

        out = self.model.inference(self.full_data.x.cpu(), inference_loader, self.device)

        results = {}
        for split, idx in self.split_idx.items():
            y_pred = out[idx].argmax(dim=-1, keepdim=True)
            y_true = self.full_data.y.cpu()[idx]
            results[split] = self.evaluator.eval({
                "y_true": y_true,
                "y_pred": y_pred,
            })["acc"]

        return {
            "accuracy" : results["valid"],
            "train_acc": results["train"],
            "val_acc"  : results["valid"],
            "test_acc" : results["test"],
            "loss"     : 0.0,   # Loss not computed at eval time for GNNs
        }