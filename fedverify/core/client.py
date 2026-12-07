"""
fedverify/core/client.py

FederatedClient -- model-agnostic local training logic.

Each client holds:
  - A node/sample index set defining their local data partition
  - A reference to their local dataloader
  - No knowledge of what model architecture it is training

The client's only job is to:
  1. Receive global weights from the server
  2. Initialize its local model copy with those weights
  3. Run train_round() for the specified epochs
  4. Return the updated weight state dict to the server

Phase 2 additions:
  - Spectral Score attached to submission (handled by SpectralFilter)

Phase 3 additions:
  - ZK proof (SumCheckGKR) proving honest gradient computation
  - Proof is generated from the weight transition and attached to
    the return dict for the server's ZKVerificationFilter
"""

import torch
import copy
import time
from typing import Any, Dict, Optional
from .model_registry import FederatedModel


class FederatedClient:
    """
    Represents a single participant in the federated learning system.

    Architecture-agnostic: operates entirely through the FederatedModel
    interface. Has no knowledge of whether it is training a GNN, CNN,
    MLP, or transformer.
    """

    def __init__(
        self,
        client_id: int,
        dataloader: Any,
        fed_model: FederatedModel,
        enable_zkp: bool = True,
    ):
        """
        Args:
            client_id  : unique integer identifier for this client
            dataloader : local data loader (pre-partitioned by DataPartitioner)
            fed_model  : a FederatedModel instance (any architecture)
            enable_zkp : if True, generate a SumCheckGKR proof each round
                         (Phase 3). Set to False for Phase 1/2 backward compat.
        """
        self.client_id  = client_id
        self.dataloader = dataloader
        self.fed_model  = fed_model
        self.enable_zkp = enable_zkp
        self._zkp_prover = None
        if enable_zkp:
            from fedverify.security.zkp_prover import SumCheckProver
            self._zkp_prover = SumCheckProver(trace_dimensions=64)

    def train(
        self,
        global_weights: Dict[str, torch.Tensor],
        local_epochs: int = 1,
        lr: float = 0.01,
        round_num: Optional[int] = None,
        **kwargs,
    ) -> Dict:
        """
        Core client operation. Called once per federated round by the server.

        Steps:
          1. Load global weights into local model copy
          2. Run local training via train_round()
          3. Return updated weights + metadata

        Args:
            global_weights : state dict broadcast by the server
            local_epochs   : number of local training epochs
            lr             : learning rate

        Returns:
            dict containing:
              "client_id"     : int
              "weights"       : updated state dict (CPU tensors)
              "num_samples"   : number of training samples (for weighted averaging)
              "train_time_s"  : wall-clock training time in seconds
              "loss"          : average training loss (if returned by train_round)

        Phase 3 additions:
              "zk_proof" : GradientProof (from SumCheckGKR prover)
        """
        # Snapshot the global weights BEFORE training (needed for ZKP)
        pre_train_weights = copy.deepcopy(global_weights)

        # Initialize local model from current global weights
        self.fed_model.set_weights(global_weights)

        # Time the local training
        start = time.time()
        updated_weights = self.fed_model.train_round(
            dataloader = self.dataloader,
            epochs     = local_epochs,
            lr         = lr,
        )
        elapsed = time.time() - start

        # Count samples for weighted FedAvg
        num_samples = self._count_samples()

        result = {
            "client_id"   : self.client_id,
            "weights"     : updated_weights,
            "num_samples" : num_samples,
            "train_time_s": round(elapsed, 3),
            "lr"          : lr,
        }

        # Phase 3: Generate ZK proof of honest computation.
        # claimed_batch_size = num_samples * local_epochs is a real (if
        # loose for multi-step training) rank bound on the cumulative
        # weight delta: an honest SGD step over B examples yields a
        # gradient of rank <= B, and rank is subadditive over the sum of
        # local_epochs*num_batches such steps -- see tensor_sumcheck.py's
        # module docstring for the soundness argument this closes.
        if self._zkp_prover is not None:
            claimed_batch_size = max(1, num_samples * local_epochs)
            proof = self._zkp_prover.generate_proof(
                initial_weights    = pre_train_weights,
                final_weights      = updated_weights,
                claimed_batch_size = claimed_batch_size,
                lr                 = lr,
            )
            result["zk_proof"] = proof

        return result

    def _count_samples(self) -> int:
        """Counts total samples in the local dataloader."""
        try:
            return len(self.dataloader.dataset)
        except AttributeError:
            # Fallback for dataloaders without .dataset attribute
            return sum(
                batch[1].size(0) if isinstance(batch, (list, tuple)) else 1
                for batch in self.dataloader
            )