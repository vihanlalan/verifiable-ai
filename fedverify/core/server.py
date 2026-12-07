"""
fedverify/core/server.py

FederatedServer -- coordinates the federated learning rounds.

Responsibilities:
  1. Maintain the global model
  2. Broadcast global weights to all clients each round
  3. Collect client updates
  4. Pass updates through the aggregation pipeline
  5. Evaluate and log global model performance
  6. Save checkpoints

The aggregation pipeline is explicitly pluggable:
  - Phase 1: plain FedAvg
  - Phase 2: SpectralFilter -> FedAvg
  - Phase 3: ZKVerifier -> SpectralFilter -> FedAvg

This design means Phases 2 and 3 inject their components
without touching any server logic -- they simply pass a
different aggregation_fn at construction time.
"""

import torch
import os
import json
import copy
from typing import List, Callable, Optional, Dict, Any
from .client import FederatedClient
from .model_registry import FederatedModel


# ------------------------------------------------------------------
# Default Aggregation: Weighted FedAvg
# ------------------------------------------------------------------

def weighted_fedavg(
    updates: List[Dict],
    global_model: FederatedModel,
) -> Dict[str, torch.Tensor]:
    """
    Weighted Federated Averaging.

    Weights each client's contribution by their number of training samples.
    More data = more influence on the global model.
    This is the standard FedAvg formulation from McMahan et al. 2017.

    Args:
        updates      : list of client return dicts (from FederatedClient.train())
        global_model : the current global FederatedModel (used for key reference)

    Returns:
        Aggregated state dict (CPU tensors)

    NOTE for Phase 2:
        SpectralFilter will wrap this function. It will filter `updates`
        before passing the survivors here. This function itself never changes.
    """
    total_samples = sum(u["num_samples"] for u in updates)
    global_dict   = global_model.get_weights()

    for key in global_dict.keys():
        weighted_sum = torch.zeros_like(global_dict[key], dtype=torch.float32)
        for update in updates:
            weight = update["num_samples"] / total_samples
            # Client updates come back as CPU tensors (train_round moves the
            # model to CPU before returning); the global model may live on
            # CUDA, so align devices before accumulating.
            weighted_sum += update["weights"][key].float().to(weighted_sum.device) * weight
        global_dict[key] = weighted_sum

    return global_dict


# ------------------------------------------------------------------
# FederatedServer
# ------------------------------------------------------------------

class FederatedServer:
    """
    Orchestrates the federated learning process across all rounds.

    The server is entirely model-agnostic -- it interacts with the
    global model only through the FederatedModel interface.
    """

    def __init__(
        self,
        global_model: FederatedModel,
        clients: List[FederatedClient],
        eval_dataloader: Any,
        aggregation_fn: Callable = None,
        checkpoint_dir: str = "./checkpoints",
    ):
        """
        Args:
            global_model     : the FederatedModel instance holding global weights
            clients          : list of FederatedClient instances
            eval_dataloader  : dataloader used for global model evaluation
            aggregation_fn   : callable(updates, global_model) -> state_dict
                               Defaults to weighted_fedavg.
                               Pass a custom function here in Phase 2 to inject
                               the spectral filter without modifying this class.
            checkpoint_dir   : directory to save round checkpoints
        """
        self.global_model    = global_model
        self.clients         = clients
        self.eval_dataloader = eval_dataloader
        self.aggregation_fn  = aggregation_fn or weighted_fedavg
        self.checkpoint_dir  = checkpoint_dir
        self.history         = []
        self.best_metric     = 0.0
        self.best_weights    = None

        os.makedirs(checkpoint_dir, exist_ok=True)

    def run(
        self,
        global_rounds: int,
        local_epochs: int  = 1,
        lr: float          = 0.01,
        verbose: bool      = True,
    ) -> List[Dict]:
        """
        Executes the full federated training loop.

        Args:
            global_rounds : number of communication rounds
            local_epochs  : local epochs per client per round
            lr            : learning rate for all clients
            verbose       : whether to print round summaries

        Returns:
            Training history as a list of per-round dicts
        """
        if verbose:
            self._print_header(global_rounds, local_epochs, lr)

        for round_num in range(1, global_rounds + 1):
            round_log = self._run_round(round_num, local_epochs, lr, verbose)
            self.history.append(round_log)

            # Save best model by primary metric
            primary = round_log["eval"].get("accuracy", 0.0)
            if primary > self.best_metric:
                self.best_metric  = primary
                self.best_weights = self.global_model.get_weights()
                self._save_checkpoint(round_num, round_log, is_best=True)

        if verbose:
            self._print_footer()

        return self.history

    def _run_round(
        self,
        round_num: int,
        local_epochs: int,
        lr: float,
        verbose: bool,
    ) -> Dict:
        """Executes a single federated round."""

        # 1. Broadcast: get current global weights
        global_weights = self.global_model.get_weights()

        # 2. Local Training: each client trains on their partition
        client_updates = []
        total_train_time = 0.0

        for client in self.clients:
            update = client.train(global_weights, local_epochs, lr, round_num=round_num)
            client_updates.append(update)
            total_train_time += update["train_time_s"]

        # 3. Aggregation: pass through the pluggable aggregation pipeline
        #    Phase 1: weighted_fedavg(updates, global_model)
        #    Phase 2: spectral_filter(updates) -> weighted_fedavg(survivors, global_model)
        #    Phase 3: zk_verify(updates) -> spectral_filter -> weighted_fedavg
        aggregated_weights = self.aggregation_fn(client_updates, self.global_model)
        self.global_model.set_weights(aggregated_weights)

        # 4. Evaluate global model
        eval_metrics = self.global_model.evaluate(self.eval_dataloader)

        # 5. Log round results
        round_log = {
            "round"          : round_num,
            "eval"           : eval_metrics,
            "num_clients"    : len(client_updates),
            "avg_train_time" : round(total_train_time / len(client_updates), 3),
        }

        if verbose:
            self._print_round(round_log)

        return round_log

    def _save_checkpoint(self, round_num: int, round_log: Dict, is_best: bool = False):
        """Saves model weights and training log to disk."""
        filename = "best_model.pt" if is_best else f"round_{round_num}.pt"
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            "round"            : round_num,
            "model_state_dict" : self.global_model.get_weights(),
            "eval_metrics"     : round_log["eval"],
            "history"          : self.history,
        }, path)

    def save_history(self, path: str = "./training_history.json"):
        """Saves the full training history to JSON for analysis."""
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def _print_header(self, rounds, epochs, lr):
        print("\n" + "=" * 65)
        print("  FedVerify -- Federated Training")
        print("=" * 65)
        print(f"  Clients        : {len(self.clients)}")
        print(f"  Global Rounds  : {rounds}")
        print(f"  Local Epochs   : {epochs}")
        print(f"  Learning Rate  : {lr}")
        print(f"  Aggregation    : {self.aggregation_fn.__name__}")
        print("=" * 65)
        print(f"  {'Round':<8} {'Accuracy':>10} {'Loss':>10} {'Avg Time':>12}")
        print("-" * 65)

    def _print_round(self, log: Dict):
        acc  = log["eval"].get("accuracy", 0.0)
        loss = log["eval"].get("loss", 0.0)
        t    = log["avg_train_time"]
        print(f"  {log['round']:<8} {acc:>10.4f} {loss:>10.4f} {t:>10.3f}s")

    def _print_footer(self):
        print("-" * 65)
        print(f"  Best Accuracy  : {self.best_metric:.4f}")
        print(f"  Checkpoint     : {self.checkpoint_dir}/best_model.pt")
        print("=" * 65 + "\n")