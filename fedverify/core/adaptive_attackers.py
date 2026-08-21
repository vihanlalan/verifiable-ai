"""
fedverify/core/adaptive_attackers.py

Adaptive poisoning adversaries -- attackers that account for FedVerify's
defenses instead of ignoring them, addressing the README's documented
"Research Limitations" gap: "Adaptive attacks (gradient clipping evasion,
norm-bounded poisoning) are not tested."

Both attackers here still poison via label-flipping (inherited from
MaliciousClient in attackers.py) but additionally rescale the resulting
update delta to stay within a target L2 norm, simulating an attacker who
knows (or estimates) what a "normal-looking" update norm is and stays
inside that envelope specifically to evade SpectralFilter's SVD/MAD
outlier detection.

Two variants:
  NormConstrainedMaliciousClient -- clips to a fixed, pre-specified norm
      (the "norm-bounded poisoning" attack: pick a bound and never exceed it).
  AdaptiveNormMaliciousClient    -- clips to a norm read from a shared
      NormOracle that the experiment loop updates each round with a live
      estimate of "what honest updates currently look like" (the
      "gradient clipping evasion" attack: track the moving target).

References:
  - Fang et al., "Local Model Poisoning Attacks to Byzantine-Robust
    Federated Learning", USENIX Security 2020
  - Baruch et al., "A Little Is Enough: Circumventing Defenses For
    Distributed Learning", NeurIPS 2019
"""

from typing import Callable, Dict, Optional

import torch
from torch.utils.data import DataLoader

from .attackers import MaliciousClient
from .model_registry import FederatedModel


class NormOracle:
    """
    Shared mutable estimate of "typical honest update norm", updated by
    the experiment loop each round (e.g. from the median norm among
    clients known/assumed honest) and read by AdaptiveNormMaliciousClient.

    This models a semi-omniscient adaptive attacker who observes population
    statistics (a standard, if strong, assumption in the Byzantine-robust
    FL literature -- see Baruch et al. 2019) without granting them access
    to other clients' raw updates.
    """

    def __init__(self, initial_estimate: float = 1.0):
        self.estimate = initial_estimate

    def update(self, value: float):
        self.estimate = float(value)


def _clip_update_to_norm(
    global_weights: Dict[str, torch.Tensor],
    local_weights: Dict[str, torch.Tensor],
    target_norm: float,
) -> Dict[str, torch.Tensor]:
    """
    Rescales delta = local - global so that ||delta||_2 == target_norm
    (a no-op if the delta is already at or under the target and
    `shrink_only` behavior is not requested -- here we always rescale to
    exactly the target when it differs, matching the standard
    norm-bounded-poisoning formulation which maximizes attack strength
    subject to the norm constraint).
    """
    clipped = {}
    total_sq = 0.0
    deltas = {}
    global_vals = {}
    for key in global_weights:
        # local_weights may be CPU (train_round's convention) while
        # global_weights can still be on CUDA -- align devices first.
        global_vals[key] = global_weights[key].float().to(local_weights[key].device)
        delta = local_weights[key].float() - global_vals[key]
        deltas[key] = delta
        total_sq += float((delta ** 2).sum())

    current_norm = total_sq ** 0.5
    if current_norm < 1e-12:
        return {k: global_vals[k].clone() for k in global_weights}

    scale = target_norm / current_norm
    for key in global_weights:
        clipped[key] = global_vals[key] + deltas[key] * scale

    return clipped


class NormConstrainedMaliciousClient(MaliciousClient):
    """
    Norm-bounded poisoning: label-flips as usual, then clips the resulting
    update delta to a fixed L2 norm bound, so the update's *magnitude*
    looks like a normal client's even though its *direction* is poisoned.

    Tests whether SpectralFilter's SVD projection score (which depends on
    both direction and magnitude) still flags a poisoned update once its
    magnitude is disguised.
    """

    def __init__(self, *args, norm_bound: float, **kwargs):
        """
        Args:
            norm_bound : fixed L2 norm to clip the poisoned delta to.
            (all other args identical to MaliciousClient)
        """
        super().__init__(*args, **kwargs)
        self.norm_bound = norm_bound

    def train(
        self,
        global_weights: Dict[str, torch.Tensor],
        local_epochs: int = 1,
        lr: float = 0.01,
        round_num: Optional[int] = None,
    ) -> Dict:
        result = super().train(global_weights, local_epochs, lr, round_num)

        attack_active = round_num is None or round_num >= self.attack_start_round
        if attack_active:
            result["weights"] = _clip_update_to_norm(
                global_weights, result["weights"], self.norm_bound
            )
            result["clipped_norm"] = self.norm_bound

        return result

    @property
    def attack_label(self) -> str:
        return f"norm_bounded(bound={self.norm_bound})"


class AdaptiveNormMaliciousClient(MaliciousClient):
    """
    Gradient-clipping evasion: like NormConstrainedMaliciousClient, but the
    clip target is read each round from a shared NormOracle instead of
    being fixed -- the attacker tracks the population's current "normal"
    norm and always disguises itself just inside it.
    """

    def __init__(self, *args, norm_oracle: NormOracle, norm_multiplier: float = 1.0, **kwargs):
        """
        Args:
            norm_oracle      : shared NormOracle updated by the experiment
                                loop each round with the current honest-norm
                                estimate.
            norm_multiplier  : safety margin -- clip to
                                norm_oracle.estimate * norm_multiplier
                                (1.0 = match exactly; <1.0 = stay safely
                                under the estimate).
        """
        super().__init__(*args, **kwargs)
        self.norm_oracle = norm_oracle
        self.norm_multiplier = norm_multiplier

    def train(
        self,
        global_weights: Dict[str, torch.Tensor],
        local_epochs: int = 1,
        lr: float = 0.01,
        round_num: Optional[int] = None,
    ) -> Dict:
        result = super().train(global_weights, local_epochs, lr, round_num)

        attack_active = round_num is None or round_num >= self.attack_start_round
        if attack_active:
            target_norm = self.norm_oracle.estimate * self.norm_multiplier
            result["weights"] = _clip_update_to_norm(
                global_weights, result["weights"], target_norm
            )
            result["clipped_norm"] = target_norm

        return result

    @property
    def attack_label(self) -> str:
        return f"adaptive_norm(mult={self.norm_multiplier})"


def compute_median_update_norm(
    updates,
    global_model: FederatedModel,
) -> float:
    """
    Helper for the experiment loop: computes the median L2 delta-norm
    across a set of (presumed honest) client updates, for feeding into a
    NormOracle after each round.
    """
    from fedverify.security.tensor_utils import flatten_state_dict

    global_flat = flatten_state_dict(global_model.get_weights())
    norms = []
    for u in updates:
        delta = flatten_state_dict(u["weights"]) - global_flat
        norms.append(float(delta.norm(p=2)))
    norms.sort()
    n = len(norms)
    if n == 0:
        return 1.0
    mid = n // 2
    if n % 2 == 1:
        return norms[mid]
    return 0.5 * (norms[mid - 1] + norms[mid])
