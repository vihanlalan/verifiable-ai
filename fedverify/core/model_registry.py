"""
fedverify/core/model_registry.py

Defines the FederatedModel interface -- the abstraction that decouples
the security pipeline from any specific model architecture.

Any PyTorch model can participate in the federated framework by either:
  1. Subclassing FederatedModel directly, or
  2. Wrapping an existing nn.Module with register_model()

The harness never calls model-specific methods. It only ever calls:
  - get_weights()       : extract flat weight vector
  - set_weights()       : load flat weight vector back into model
  - train_round()       : run local training, return updated weights
  - evaluate()          : return a scalar metric on provided data

This interface is what Phases 2, 3, 4, and 5 will consume.
Nothing downstream needs to change when the model changes.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import copy


class FederatedModel(ABC):
    """
    Abstract base class for any model participating in the federated framework.

    Subclass this and implement train_round() and evaluate().
    All weight serialization and deserialization is handled here.
    """

    def __init__(self, model: nn.Module, device: torch.device):
        self.model  = model.to(device)
        self.device = device

    # ------------------------------------------------------------------
    # Weight Interface
    # These methods are called by FederatedClient and FederatedServer.
    # They operate on state_dict -- architecture agnostic by definition.
    # ------------------------------------------------------------------

    def get_weights(self) -> Dict[str, torch.Tensor]:
        """
        Returns a deep copy of the model's current state dict.
        Deep copy ensures the server's global model is never
        accidentally mutated by client-side operations.
        """
        return copy.deepcopy(self.model.state_dict())

    def set_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """
        Loads a state dict into the model.
        Called by the server after aggregation to update the global model,
        and by clients to initialize from the latest global weights.
        """
        self.model.load_state_dict(state_dict)

    def get_flat_weights(self) -> torch.Tensor:
        """
        Returns all model parameters as a single flat 1D tensor.
        This is the representation the Phase 2 spectral filter operates on --
        SVD requires vectors, not nested state dicts.
        """
        return torch.cat([
            p.data.cpu().flatten()
            for p in self.model.parameters()
        ])

    def set_flat_weights(self, flat_weights: torch.Tensor) -> None:
        """
        Reconstructs and loads model parameters from a flat 1D tensor.
        Inverse of get_flat_weights().
        """
        pointer = 0
        for p in self.model.parameters():
            numel = p.numel()
            p.data = flat_weights[pointer:pointer + numel].reshape(p.shape).to(self.device)
            pointer += numel

    def clone(self) -> "FederatedModel":
        """
        Returns a deep copy of this FederatedModel instance.
        Used by clients to create local copies without modifying the global model.
        """
        cloned = copy.deepcopy(self)
        cloned.device = self.device
        cloned.model  = cloned.model.to(self.device)
        return cloned

    # ------------------------------------------------------------------
    # Abstract Interface
    # Subclasses must implement these two methods.
    # ------------------------------------------------------------------

    @abstractmethod
    def train_round(
        self,
        dataloader: Any,
        epochs: int,
        lr: float,
    ) -> Dict[str, torch.Tensor]:
        """
        Runs local training for the specified number of epochs.

        Args:
            dataloader : any iterable that yields (input, target) batches
            epochs     : number of local training epochs
            lr         : learning rate

        Returns:
            state_dict of updated weights (CPU tensors)

        This is the only method that contains model-specific logic.
        Everything else in the framework is architecture-agnostic.
        """
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, dataloader: Any) -> Dict[str, float]:
        """
        Evaluates the model on the provided dataloader.

        Returns:
            dict with at minimum {"accuracy": float}
            May include additional metrics (loss, f1, etc.)
        """
        raise NotImplementedError


# ------------------------------------------------------------------
# register_model() -- convenience wrapper
# Allows wrapping an existing nn.Module without subclassing
# ------------------------------------------------------------------

def register_model(
    model: nn.Module,
    train_fn: Any,
    eval_fn: Any,
    device: torch.device,
) -> FederatedModel:
    """
    Wraps an existing nn.Module into the FederatedModel interface
    without requiring a subclass.

    Args:
        model    : any nn.Module
        train_fn : callable(model, dataloader, epochs, lr) -> state_dict
        eval_fn  : callable(model, dataloader) -> dict
        device   : torch.device

    Returns:
        A FederatedModel instance wrapping the provided model.

    Example:
        fed_model = register_model(
            model    = MyCustomCNN(),
            train_fn = my_train_function,
            eval_fn  = my_eval_function,
            device   = torch.device("cuda"),
        )
    """

    class _WrappedModel(FederatedModel):
        def __init__(self):
            super().__init__(model, device)
            self._train_fn = train_fn
            self._eval_fn  = eval_fn

        def train_round(self, dataloader, epochs, lr):
            return self._train_fn(self.model, dataloader, epochs, lr)

        def evaluate(self, dataloader):
            return self._eval_fn(self.model, dataloader)

    return _WrappedModel()