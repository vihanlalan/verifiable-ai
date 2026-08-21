"""
fedverify/models/mlp.py

Standard MLP implementation conforming to the FederatedModel interface.

Test case 2 for Phase 1 validation.
Dataset : MNIST
Task    : Image classification (10 classes)

Purpose:
  This model exists purely to validate that the federated harness
  is genuinely model-agnostic. If GraphSAGE (a GNN on graph data)
  and MLP (a standard network on image data) both run through the
  same FederatedClient and FederatedServer without any harness
  modification, Phase 1 is complete.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Any, Dict

from fedverify.core.model_registry import FederatedModel


# ------------------------------------------------------------------
# Network Architecture
# ------------------------------------------------------------------

class _MLPNet(nn.Module):
    """Standard MLP for MNIST. Internal class."""

    def __init__(
        self,
        input_dim: int   = 784,
        hidden_dim: int  = 128,
        output_dim: int  = 10,
        dropout: float   = 0.2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------------
# FederatedModel Implementation
# ------------------------------------------------------------------

class MLPModel(FederatedModel):
    """
    MLP wrapped in the FederatedModel interface.

    Identical interface to GraphSAGEModel -- the server and clients
    cannot distinguish between the two.
    """

    def __init__(
        self,
        input_dim: int       = 784,
        hidden_dim: int      = 128,
        output_dim: int      = 10,
        dropout: float       = 0.2,
        device: torch.device = torch.device("cpu"),
    ):
        net = _MLPNet(input_dim, hidden_dim, output_dim, dropout)
        super().__init__(net, device)
        self.criterion = nn.CrossEntropyLoss()

    def train_round(
        self,
        dataloader: Any,
        epochs: int,
        lr: float,
    ) -> Dict[str, torch.Tensor]:
        """
        Trains MLP on local image data.
        Returns updated state dict on CPU.
        """
        # train_round always leaves self.model on CPU at the end (see the
        # return line below), so it must be moved back to self.device here
        # -- otherwise round 2+ crashes with a CPU/CUDA mismatch against the
        # data, which train_round *does* move to self.device every round.
        self.model.to(self.device)
        optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        self.model.train()

        total_loss = 0.0
        batches    = 0

        for _ in range(epochs):
            for data, target in dataloader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                out  = self.model(data)
                loss = self.criterion(out, target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                batches    += 1

        # Return CPU state dict (standard across all models)
        return self.model.cpu().state_dict()

    def evaluate(self, dataloader: Any) -> Dict[str, float]:
        """
        Standard accuracy + loss evaluation on the test set.
        """
        self.model.to(self.device).eval()
        correct    = 0
        total      = 0
        total_loss = 0.0

        with torch.no_grad():
            for data, target in dataloader:
                data, target = data.to(self.device), target.to(self.device)
                out  = self.model(data)
                loss = self.criterion(out, target)
                total_loss += loss.item()
                pred        = out.argmax(dim=1)
                correct    += pred.eq(target).sum().item()
                total      += target.size(0)

        return {
            "accuracy": correct / total,
            "loss"    : total_loss / len(dataloader),
        }