"""
fedverify/core/attackers.py

MaliciousClient -- a poisoning adversary for federated learning.

Subclasses FederatedClient and injects a targeted label-flipping
attack before each local training round. The server sees the same
return dict shape as any honest client, so the attack is invisible
at the protocol level.

Attack strategies:
  1. Label Flipping  : deterministic pairwise label swaps
  2. Scaling         : optional amplification of the poisoned update
                       to overwhelm honest contributions during averaging

References:
  - Bagdasaryan et al., "How to Backdoor Federated Learning", 2020
  - Fang et al., "Local Model Poisoning Attacks to Byzantine-Robust FL", 2020
"""

import torch
import time
import copy
from typing import Any, Dict, Optional, Callable, List
from torch.utils.data import DataLoader, Dataset

from .client import FederatedClient
from .model_registry import FederatedModel


# ------------------------------------------------------------------
# Label-Flipping Dataset Wrapper
# ------------------------------------------------------------------

class _LabelFlipDataset(Dataset):
    """
    Wraps an existing dataset and applies a label mapping function
    to every target before returning it.

    The underlying data (images, features) is untouched --
    only the labels are corrupted.
    """

    def __init__(self, base_dataset: Dataset, flip_fn: Callable[[int], int]):
        self.base_dataset = base_dataset
        self.flip_fn      = flip_fn

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        data, target = self.base_dataset[idx]
        return data, self.flip_fn(target)


# ------------------------------------------------------------------
# Default Flip Maps
# ------------------------------------------------------------------

def pairwise_flip(label: int) -> int:
    """
    Deterministic pairwise flip for 10-class problems (MNIST, CIFAR-10).
    Swaps: 0?9, 1?8, 2?7, 3?6, 4?5

    This is a strong targeted attack -- every class is mapped to
    a semantically distant counterpart.
    """
    flip_map = {0: 9, 9: 0, 1: 8, 8: 1, 2: 7, 7: 2, 3: 6, 6: 3, 4: 5, 5: 4}
    return flip_map.get(label, label)


def random_flip(label: int, num_classes: int = 10) -> int:
    """Maps every label to a random different class."""
    import random
    candidates = [c for c in range(num_classes) if c != label]
    return random.choice(candidates)


def targeted_flip_factory(source_label: int, target_label: int):
    """Returns a flip function that only maps a single source class to a target class."""
    def _flip(label: int) -> int:
        return target_label if int(label) == int(source_label) else int(label)

    return _flip


# ------------------------------------------------------------------
# MaliciousClient
# ------------------------------------------------------------------

class MaliciousClient(FederatedClient):
    """
    A poisoning adversary disguised as a normal federated participant.

    Inherits the full FederatedClient protocol but poisons labels
    before training and optionally scales the resulting update
    to amplify its influence on the global model.

    The server cannot distinguish this client from honest ones
    at the protocol level -- the return dict has identical structure.
    Tensor-SumCheck (Tier 1) correctly ACCEPTS the proof because
    poisoned SGD is still rank-bounded SGD; detection relies on
    DW-SVD spectral filtering (Tier 2) to identify statistical
    outliers in the weight-update distribution.
    """

    def __init__(
        self,
        client_id: int,
        dataloader: DataLoader,
        fed_model: FederatedModel,
        flip_fn: Callable[[int], int] = None,
        scale_factor: float = 1.0,
        boost_factor: float = 1.0,
        attack_start_round: int = 1,
        source_label: int = 7,
        target_label: int = 1,
        attack_name: str = "label_flip",
        enable_zkp: bool = True,
        forge_consistent_trace: bool = True,
        defer_step_proofs: bool = False,
    ):
        """
        Args:
            client_id    : unique identifier (same as FederatedClient)
            dataloader   : original (clean) data loader
            fed_model    : a FederatedModel instance
            flip_fn      : callable(label: int) -> int, the label corruption function
                           Defaults to pairwise_flip (0?9, 1?8, ...)
            scale_factor : multiplier on the poisoned update delta.
                           1.0 = no scaling, >1.0 = amplified attack.
                           Applied as: poisoned_weights = global + scale * (poisoned - global)
            boost_factor : extra multiplier applied to the final poisoned
                           update before it is returned to the server.
                           This is the model-replacement / gradient-boosting
                           factor used in benchmark simulations.
            attack_start_round : federated round at which the client starts
                                 poisoning. Use >1 to simulate a sleeper
                                 attacker who behaves honestly first.
            source_label : source class for the backdoor trigger.
            target_label : target class to force the model toward.
            attack_name  : human-readable attack name for logging
            enable_zkp   : if True, submit a per-step Tier 1 trace
                           (fedverify/security/step_trace.py). Poisoned SGD
                           still yields rank-bounded gradients, so a
                           consistent trace passes Tier 1 -- detection of
                           semantic attacks is DW-SVD's (Tier 2) job.
            forge_consistent_trace : when the attack edits the update after
                           training, rewrite the trace so it replays to the
                           edited weights (strongest attacker, default).
                           False submits the real trace, which Tier 1's
                           replay check rejects.
        """
        super().__init__(client_id, dataloader, fed_model, enable_zkp, defer_step_proofs)
        self.flip_fn      = flip_fn or pairwise_flip
        self.scale_factor = scale_factor
        self.boost_factor = boost_factor
        self.attack_start_round = attack_start_round
        self.source_label = int(source_label)
        self.target_label = int(target_label)
        self.attack_name  = attack_name
        self.forge_consistent_trace = forge_consistent_trace

        # Build a poisoned dataloader by wrapping the underlying dataset
        self._poisoned_loader = self._build_poisoned_loader(dataloader)

    def _build_poisoned_loader(self, original_loader: DataLoader) -> DataLoader:
        """
        Creates a new DataLoader with the same configuration as the original,
        but wrapping the dataset with label flipping.
        """
        poisoned_dataset = _LabelFlipDataset(
            base_dataset = original_loader.dataset,
            flip_fn      = self.flip_fn,
        )
        return DataLoader(
            poisoned_dataset,
            batch_size  = original_loader.batch_size,
            shuffle     = True,
            num_workers = original_loader.num_workers,
            pin_memory  = original_loader.pin_memory,
            # Must match the original loader's drop_last, or a stray final
            # batch of size 1 can crash BatchNorm1d during training even
            # when the caller explicitly set drop_last=True upstream.
            drop_last   = getattr(original_loader, "drop_last", False),
        )

    def train(
        self,
        global_weights: Dict[str, torch.Tensor],
        local_epochs: int = 1,
        lr: float = 0.01,
        round_num: Optional[int] = None,
    ) -> Dict:
        """
        Poisoned training round.

        Steps:
          1. Load global weights (same as honest client)
          2. Train on POISONED data (flipped labels)
          3. Optionally scale the update to amplify the attack
          4. Generate a Tensor-SumCheck proof (Phase 3)
             The proof is ALGEBRAICALLY VALID (rank ≤ batch_size) because
             poisoned SGD is still valid SGD. Tensor-SumCheck (Tier 1)
             correctly accepts it. Detection of semantic attacks (label-flip,
             backdoor, scaling) is the responsibility of DW-SVD (Tier 2).
          5. Return the poisoned update (same dict format)
        """
        # Snapshot global weights for the Tier 1 trace replay
        pre_train_weights = copy.deepcopy(global_weights)

        # Load global weights into local model
        self.fed_model.set_weights(global_weights)

        # Sleeper attacker mode: remain honest until the attack round.
        attack_active = (round_num is None and self.attack_start_round <= 1) or (
            round_num is not None and round_num >= self.attack_start_round
        )
        training_loader = self._poisoned_loader if attack_active else self.dataloader

        # Train on clean or poisoned data depending on the round
        recorder = None
        start = time.time()
        if self.enable_zkp:
            from fedverify.security.step_trace import TraceRecorder
            with TraceRecorder(self.fed_model.model) as recorder:
                updated_weights = self.fed_model.train_round(
                    dataloader = training_loader,
                    epochs     = local_epochs,
                    lr         = lr,
                )
        else:
            updated_weights = self.fed_model.train_round(
                dataloader = training_loader,
                epochs     = local_epochs,
                lr         = lr,
            )
        elapsed = time.time() - start

        if attack_active:
            # Optional: scale the poisoned update to amplify the attack
            if self.scale_factor != 1.0:
                updated_weights = self._scale_update(
                    global_weights, updated_weights, self.scale_factor
                )

            # Targeted logit shift: manipulate only the final classification
            # layer so the backdoor is strong while clean accuracy stays high.
            updated_weights = self._apply_targeted_logit_shift(
                global_weights=global_weights,
                local_weights=updated_weights,
                source_label=self.source_label,
                target_label=self.target_label,
                boost_factor=self.boost_factor,
            )

        num_samples = self._count_samples()

        result = {
            "client_id"   : self.client_id,
            "weights"     : updated_weights,
            "num_samples" : num_samples,
            "train_time_s": round(elapsed, 3),
            "lr"          : lr,
        }

        # Phase 3: per-step Tier 1 trace (see fedverify/security/step_trace.py).
        # The honest-round trace is the real one. When the attack is active
        # the submitted weights were edited AFTER training (50x scaling +
        # output-layer logit shift), so the real trace no longer replays to
        # them:
        #   forge_consistent_trace=False -- naive attacker submits its real
        #       trace; Tier 1's replay check rejects it (REPLAY_MISMATCH).
        #   forge_consistent_trace=True (default, the strongest attacker) --
        #       rewrites the trace to replay exactly to the poisoned weights
        #       (gradients x scale, plus one residual step). Every gradient
        #       stays rank <= B: scaling preserves rank and the residual only
        #       touches the 10x128 output layer, whose rank ceiling (10) is
        #       below B. It therefore PASSES Tier 1 -- correctly, since
        #       Tier 1 checks computational structure, not data honesty --
        #       and detection is DW-SVD's (Tier 2) job.
        if recorder is not None:
            from fedverify.core.client import _loader_batch_size
            from fedverify.security.step_trace import forge_trace_for_target

            batch_bound = _loader_batch_size(self.dataloader)
            grads = None
            if attack_active and self.forge_consistent_trace:
                names = [n for n, p in self.fed_model.model.named_parameters() if p.requires_grad]
                grads = forge_trace_for_target(
                    optimizer   = recorder.optimizer_cfg,
                    param_names = names,
                    w0          = {n: pre_train_weights[n].detach().cpu().double().numpy() for n in names},
                    honest_grads= recorder.grads,
                    target      = {n: updated_weights[n].detach().cpu().double().numpy() for n in names},
                    scale       = self.scale_factor,
                )
            t_proof = time.time()
            result["zk_proof"] = self._submit_trace(recorder, batch_bound, grads=grads)
            result["proof_time_s"] = round(time.time() - t_proof, 3)

        return result

    @staticmethod
    def _scale_update(
        global_w: Dict[str, torch.Tensor],
        local_w: Dict[str, torch.Tensor],
        scale: float,
    ) -> Dict[str, torch.Tensor]:
        """
        Scales the update delta:
            scaled = global + scale * (local - global)

        When scale > 1, this amplifies the poisoned gradient direction,
        making the attack more aggressive during averaging.
        """
        scaled = {}
        for key in global_w:
            # local_w comes back from train_round() as CPU tensors even when
            # the model trains on CUDA; global_w may still be on CUDA, so
            # align devices before the delta computation.
            global_val = global_w[key].float().to(local_w[key].device)
            delta = local_w[key].float() - global_val
            scaled[key] = global_val + scale * delta
        return scaled

    @staticmethod
    def _apply_targeted_logit_shift(
        global_weights: Dict[str, torch.Tensor],
        local_weights: Dict[str, torch.Tensor],
        source_label: int,
        target_label: int,
        boost_factor: float,
    ) -> Dict[str, torch.Tensor]:
        """
        Applies a targeted backdoor to the final classifier layer by
        boosting the target class logits and suppressing the source class.

        This is intentionally narrower than a full-model scaling attack so
        the main-task accuracy stays relatively intact while the backdoor
        activation rate rises.
        """
        attacked = {k: v.clone() for k, v in local_weights.items()}

        final_weight_key = None
        final_bias_key = None
        for key in sorted(attacked.keys()):
            value = attacked[key]
            if isinstance(value, torch.Tensor) and value.ndim == 2 and value.shape[0] >= max(source_label, target_label) + 1:
                final_weight_key = key
            if isinstance(value, torch.Tensor) and value.ndim == 1 and value.shape[0] >= max(source_label, target_label) + 1:
                final_bias_key = key

        # Fallback to the last 2D/1D tensors if exact classifier keys are not
        # easy to infer from the state dict ordering.
        if final_weight_key is None:
            for key in reversed(list(attacked.keys())):
                value = attacked[key]
                if isinstance(value, torch.Tensor) and value.ndim == 2:
                    final_weight_key = key
                    break
        if final_bias_key is None:
            for key in reversed(list(attacked.keys())):
                value = attacked[key]
                if isinstance(value, torch.Tensor) and value.ndim == 1:
                    final_bias_key = key
                    break

        if final_weight_key is not None and final_bias_key is not None:
            # local_weights is CPU (train_round always returns CPU tensors);
            # global_weights may still be on CUDA -- align devices first.
            global_weight_val = global_weights[final_weight_key].to(local_weights[final_weight_key].device)
            global_bias_val = global_weights[final_bias_key].to(local_weights[final_bias_key].device)

            weight_delta = (local_weights[final_weight_key] - global_weight_val).detach().clone()
            bias_delta = (local_weights[final_bias_key] - global_bias_val).detach().clone()

            target_strength = float(boost_factor) * 0.15
            source_strength = float(boost_factor) * 0.10

            attacked[final_weight_key] = global_weight_val.clone() + weight_delta * 1.0
            attacked[final_bias_key] = global_bias_val.clone() + bias_delta * 1.0

            attacked[final_weight_key][target_label] += target_strength
            attacked[final_weight_key][source_label] -= source_strength
            attacked[final_bias_key][target_label] += target_strength
            attacked[final_bias_key][source_label] -= source_strength

        return attacked

    # NOTE: _tamper_proof was removed. The previous implementation
    # artificially corrupted the proof's claimed_sum by multiplying a
    # 254-bit field element by a Python float, which (a) broke field
    # arithmetic silently and (b) fabricated a detection that
    # Tensor-SumCheck cannot actually achieve against semantic poisoning.
    # Poisoned SGD (label-flip, backdoor, scaling) produces algebraically
    # valid low-rank gradients that Tensor-SumCheck correctly accepts.
    # Detection of these attacks is the job of DW-SVD (Tier 2).
    # See the peer review audit for the full analysis.
