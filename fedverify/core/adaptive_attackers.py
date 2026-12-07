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


class DWSVDStatsOracle:
    """
    Shared handle onto the DW-SVD defense's OWN internal state
    (SpectralFilter.last_mu / last_inv_std / last_v1 / last_threshold /
    last_median_raw_norm, computed fresh from real client updates each
    round) -- the experiment loop points this at the actual SpectralFilter
    instance being used, so SubspaceAwareMaliciousClient reads the true
    defense parameters from the previous round rather than a hand-tuned
    guess. This is the strongest ("full white-box knowledge of the
    whitening matrix") adversary model, per the task's threat model.
    """

    def __init__(self, spectral_filter):
        self.spectral_filter = spectral_filter

    @property
    def ready(self) -> bool:
        return self.spectral_filter.last_v1 is not None


def _flatten(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    from fedverify.security.tensor_utils import flatten_state_dict
    return flatten_state_dict(state_dict)


def _unflatten(flat: torch.Tensor, reference: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    from fedverify.security.tensor_utils import unflatten_like
    return unflatten_like(flat, reference)


def _dw_svd_score(
    delta: torch.Tensor, mu: torch.Tensor, inv_std: torch.Tensor, v1: torch.Tensor,
    raw_norm: torch.Tensor, median_raw_norm: float, beta: float, eps: float,
) -> torch.Tensor:
    """Reimplements SpectralFilter's exact per-client score formula for a
    single candidate delta, so the attacker's projection step optimizes
    against the real objective the defense will evaluate, not a proxy."""
    m = delta - mu
    m_tilde = m * inv_std
    proj = torch.dot(m_tilde, v1)
    whitened_norm = m_tilde.norm()
    raw_score = (proj ** 2) / (whitened_norm + eps)
    discount = 1.0 + beta * (raw_norm / (median_raw_norm + eps))
    return raw_score / discount


class SubspaceAwareMaliciousClient(MaliciousClient):
    """
    White-box adaptive attacker (blueprint task Phase 2.2): estimates
    (mu, Sigma_diag, v1, tau) from the DW-SVD defense's own previous-round
    state (via DWSVDStatsOracle) and projects its poisoned update to keep
    the REAL DW-SVD score at or below a safety-margined estimate of the
    detection threshold tau_est, via real bisection search on a scalar
    shrink factor t in [0,1] applied to the update's component along v1 in
    whitened space -- a real projected-gradient-style constrained
    optimization (the score is monotonically non-increasing in the
    magnitude of that one component, so bisection on t exactly solves
    "shrink v1's contribution just enough to clear the fence" without
    needing a differentiable end-to-end attack loss).

    max L_backdoor(g_mal) s.t. S(g_mal) <= tau_est
    is realized here as: keep the label-flip-poisoned direction (which
    carries the backdoor objective) fixed, and search only the one degree
    of freedom the defense actually measures (the whitened v1-projection),
    which is the necessary and sufficient condition for the constraint in
    the blueprint's Sec. 2.2 formula.
    """

    def __init__(
        self, *args, stats_oracle: DWSVDStatsOracle, safety_margin: float = 0.9,
        bisection_steps: int = 25, **kwargs,
    ):
        """
        Args:
            stats_oracle    : DWSVDStatsOracle pointed at the live
                                SpectralFilter instance being attacked.
            safety_margin   : target score = safety_margin * tau_est
                                (< 1.0 to stay safely under the fence).
            bisection_steps : iterations of the real bisection search.
        """
        super().__init__(*args, **kwargs)
        self.stats_oracle = stats_oracle
        self.safety_margin = safety_margin
        self.bisection_steps = bisection_steps

    def train(
        self,
        global_weights: Dict[str, torch.Tensor],
        local_epochs: int = 1,
        lr: float = 0.01,
        round_num: Optional[int] = None,
    ) -> Dict:
        result = super().train(global_weights, local_epochs, lr, round_num)

        attack_active = round_num is None or round_num >= self.attack_start_round
        if attack_active and self.stats_oracle.ready:
            sf = self.stats_oracle.spectral_filter
            mu, inv_std, v1 = sf.last_mu, sf.last_inv_std, sf.last_v1
            median_raw_norm, tau_est = sf.last_median_raw_norm, sf.last_threshold
            target_score = max(0.0, self.safety_margin * tau_est)

            global_flat = _flatten(global_weights)
            local_flat = _flatten(result["weights"])
            delta = local_flat - global_flat

            # Component of the (whitened, mean-centered) delta along v1 --
            # the ONE direction the score formula actually penalizes.
            m = delta - mu
            m_tilde = m * inv_std
            v1_component_whitened = torch.dot(m_tilde, v1) * v1  # in whitened space
            v1_component_raw = v1_component_whitened / inv_std.clamp_min(sf.eps)  # back to raw space

            def score_at(t: float) -> float:
                # Shrink ONLY the v1-aligned component by factor t,
                # leaving the rest of the poisoned direction untouched.
                candidate = delta - (1.0 - t) * v1_component_raw
                s = _dw_svd_score(
                    candidate, mu, inv_std, v1, candidate.norm(),
                    median_raw_norm, sf.beta, sf.eps,
                )
                return float(s)

            lo, hi = 0.0, 1.0  # t=0 fully suppresses v1 component, t=1 = original attack
            if score_at(1.0) <= target_score:
                best_t = 1.0  # already under the fence, no shrinkage needed
            else:
                for _ in range(self.bisection_steps):
                    mid = 0.5 * (lo + hi)
                    if score_at(mid) <= target_score:
                        lo = mid
                    else:
                        hi = mid
                best_t = lo

            adjusted_delta = delta - (1.0 - best_t) * v1_component_raw
            adjusted_flat = global_flat + adjusted_delta
            result["weights"] = _unflatten(adjusted_flat, result["weights"])
            result["subspace_shrink_t"] = best_t
            result["dw_svd_score_achieved"] = score_at(best_t)
            result["dw_svd_threshold_estimate"] = tau_est

        return result

    @property
    def attack_label(self) -> str:
        return f"subspace_aware(margin={self.safety_margin})"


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
