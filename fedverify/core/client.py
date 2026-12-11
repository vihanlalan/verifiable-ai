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
  - Per-step training trace (fedverify/security/step_trace.py): every
    mini-batch gradient is recorded and attached as "zk_proof" for the
    server's ZKVerificationFilter (rank <= batch size per step, replay,
    sampled Tensor-SumCheck proofs)
"""

import torch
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
        defer_step_proofs: bool = False,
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
        self.defer_step_proofs = defer_step_proofs
        self._committed_trace = None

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
              "zk_proof" : StepTrace (fedverify/security/step_trace.py)
        """
        # Initialize local model from current global weights
        self.fed_model.set_weights(global_weights)

        # Time the local training. With ZK enabled, every optimizer step's
        # gradient is recorded (Tier 1 proves each step separately -- see
        # fedverify/security/step_trace.py for why a single whole-round
        # statement was vacuous).
        recorder = None
        start = time.time()
        if self.enable_zkp:
            from fedverify.security.step_trace import TraceRecorder
            with TraceRecorder(self.fed_model.model) as recorder:
                updated_weights = self.fed_model.train_round(
                    dataloader = self.dataloader,
                    epochs     = local_epochs,
                    lr         = lr,
                )
        else:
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

        # Phase 3: per-step Tier 1 trace (rank <= batch size at every step,
        # replay-bound to the submitted weights, Fiat-Shamir-sampled
        # Tensor-SumCheck proofs). The rank bound is the loader's batch
        # size; the server independently caps it at its own configured
        # value, so a client cannot loosen it.
        if recorder is not None:
            t_proof = time.time()
            result["zk_proof"] = self._submit_trace(recorder, _loader_batch_size(self.dataloader))
            result["proof_time_s"] = round(time.time() - t_proof, 3)

        return result

    def _submit_trace(self, recorder, batch_bound, grads=None):
        if not self.defer_step_proofs:
            return recorder.finalize(batch_bound=batch_bound, grads=grads)
        self._committed_trace = recorder.finalize(batch_bound=batch_bound, sample_k=0, grads=grads)
        return self._committed_trace

    def prove_trace_challenge(self, commitment, steps):
        """Answer the round's challenge against this client's submitted trace."""
        from fedverify.security.step_trace import prove_trace_steps

        trace = self._committed_trace
        if trace is None or trace.commitment != commitment:
            raise ValueError("Challenge does not name the client's current trace")
        self._committed_trace = None
        return prove_trace_steps(trace, steps)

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


def _loader_batch_size(dataloader: Any) -> int:
    """The per-step rank bound: the loader's configured batch size."""
    bs = getattr(dataloader, "batch_size", None)
    if bs is None:
        sampler = getattr(dataloader, "batch_sampler", None)
        bs = getattr(sampler, "batch_size", None)
    if bs is None:
        raise ValueError(
            "Per-step Tier 1 needs a DataLoader with a fixed batch_size (the rank bound)"
        )
    return int(bs)
