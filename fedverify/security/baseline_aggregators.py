"""
fedverify/security/baseline_aggregators.py

Byzantine-robust aggregation baselines for comparison against SpectralFilter
(spectral_filter.py). Each class follows the same aggregation-middleware
interface used throughout the pipeline:

    __call__(updates: List[Dict], global_model: FederatedModel) -> state_dict

so any of them can be dropped directly into FederatedServer(aggregation_fn=...)
exactly like SpectralFilter or ZKVerificationFilter.

All three operate on the *update deltas* (local - global), flattened to a
single vector per client, which is the standard formulation in the
Byzantine-robust FL literature.

References:
  - Blanchard et al., "Machine Learning with Adversaries: Byzantine
    Tolerant Gradient Descent" (Krum, Multi-Krum), NeurIPS 2017
  - Yin et al., "Byzantine-Robust Distributed Learning: Towards Optimal
    Statistical Rates" (Trimmed Mean, coordinate-wise median), ICML 2018
  - El Mhamdi, Guerraoui, Rouault, "The Hidden Vulnerability of
    Distributed Learning in Byzantium" (Bulyan), ICML 2018
"""

from typing import Dict, List

import torch

from fedverify.core.model_registry import FederatedModel
from fedverify.security.tensor_utils import flatten_state_dict, unflatten_like


# ------------------------------------------------------------------
# Krum / Multi-Krum
# ------------------------------------------------------------------

class KrumAggregator:
    """
    Krum (Blanchard et al. 2017): selects the client update(s) whose
    neighborhood is most "consistent" with the rest -- i.e. the update(s)
    minimizing the sum of squared distances to their n-f-2 nearest
    neighbors. A poisoned update that diverges from the honest majority
    will typically have a large score and be excluded.

    With `multi_k > 1` this is Multi-Krum: the `multi_k` lowest-scoring
    updates are selected and averaged (weighted by num_samples), which
    tends to converge faster than vanilla single-Krum while retaining the
    same robustness guarantee (multi_k must stay small relative to f).

    Requires n > 2f + 2 (n = number of clients, f = assumed Byzantine
    count) for the score to be well-defined; falls back to plain
    weighted averaging (fail-safe) if that bound isn't met.
    """

    def __init__(
        self,
        num_byzantine: int,
        multi_k: int = 1,
        verbose: bool = True,
    ):
        """
        Args:
            num_byzantine : f, the number of Byzantine clients Krum should
                            tolerate. Must satisfy n > 2f + 2 at call time.
            multi_k       : number of lowest-scoring clients to select and
                            average. 1 = standard (single-selection) Krum.
            verbose       : print per-round selection decisions
        """
        self.f = num_byzantine
        self.multi_k = multi_k
        self.verbose = verbose
        self.round_num = 0
        self.last_selected_ids: List[int] = []

    def __call__(self, updates: List[Dict], global_model: FederatedModel) -> Dict[str, torch.Tensor]:
        self.round_num += 1
        n = len(updates)

        if n <= 2 * self.f + 2:
            if self.verbose:
                print(f"  [Krum R{self.round_num}] n={n} too small for f={self.f} "
                      f"(need n > 2f+2) -- falling back to plain average")
            return _plain_weighted_average(updates, global_model)

        global_flat = flatten_state_dict(global_model.get_weights())
        deltas = torch.stack([
            flatten_state_dict(u["weights"]) - global_flat for u in updates
        ])  # (n, D)

        # Pairwise squared distances
        sq_norms = (deltas ** 2).sum(dim=1)
        dist_sq = sq_norms.unsqueeze(0) + sq_norms.unsqueeze(1) - 2 * (deltas @ deltas.T)
        dist_sq.clamp_(min=0)

        num_neighbors = n - self.f - 2  # nearest neighbors counted per client
        scores = torch.zeros(n)
        for i in range(n):
            di = dist_sq[i].clone()
            di[i] = float("inf")  # exclude self
            nearest = torch.topk(di, k=num_neighbors, largest=False).values
            scores[i] = nearest.sum()

        selected_idx = torch.topk(scores, k=min(self.multi_k, n), largest=False).indices.tolist()
        self.last_selected_ids = [updates[i]["client_id"] for i in selected_idx]

        if self.verbose:
            self._print_log(updates, scores, selected_idx)

        selected_updates = [updates[i] for i in selected_idx]
        return _plain_weighted_average(selected_updates, global_model)

    def _print_log(self, updates, scores, selected_idx):
        print(f"\n  +- Krum(f={self.f}, m={self.multi_k}) -- Round {self.round_num} ------------------")
        print(f"  |  {'Client':<10} {'Score':<14} {'Selected':<10}")
        print(f"  |  {'-' * 34}")
        selected_set = set(selected_idx)
        for i, update in enumerate(updates):
            flag = "OK SELECTED" if i in selected_set else "-"
            print(f"  |  {update['client_id']:<10} {scores[i].item():<14.4f} {flag}")
        print(f"  +--------------------------------------------\n")

    @property
    def __name__(self):
        return f"Krum(f={self.f},m={self.multi_k})"


# ------------------------------------------------------------------
# Coordinate-wise Trimmed Mean
# ------------------------------------------------------------------

class TrimmedMeanAggregator:
    """
    Coordinate-wise trimmed mean (Yin et al. 2018): for each parameter
    coordinate independently, discard the `num_byzantine` largest and
    smallest values across clients, then average the remainder.

    Requires n > 2f. Falls back to plain averaging (fail-safe) otherwise.
    """

    def __init__(self, num_byzantine: int, verbose: bool = True):
        self.f = num_byzantine
        self.verbose = verbose
        self.round_num = 0

    def __call__(self, updates: List[Dict], global_model: FederatedModel) -> Dict[str, torch.Tensor]:
        self.round_num += 1
        n = len(updates)

        if n <= 2 * self.f:
            if self.verbose:
                print(f"  [TrimmedMean R{self.round_num}] n={n} too small for f={self.f} "
                      f"(need n > 2f) -- falling back to plain average")
            return _plain_weighted_average(updates, global_model)

        weight_flats = torch.stack([flatten_state_dict(u["weights"]) for u in updates])  # (n, D)

        sorted_vals, _ = torch.sort(weight_flats, dim=0)
        trimmed = sorted_vals[self.f: n - self.f]  # (n-2f, D)
        aggregated_flat = trimmed.mean(dim=0)

        if self.verbose:
            print(f"  [TrimmedMean R{self.round_num}] n={n}, f={self.f}, "
                  f"kept {n - 2 * self.f}/{n} values per coordinate")

        reference = global_model.get_weights()
        return unflatten_like(aggregated_flat, reference)

    @property
    def __name__(self):
        return f"TrimmedMean(f={self.f})"


# ------------------------------------------------------------------
# Bulyan
# ------------------------------------------------------------------

class BulyanAggregator:
    """
    Bulyan (El Mhamdi et al. 2018): iteratively runs single-Krum selection
    to build a candidate set of theta = n - 2f clients (removing each
    selected client before the next Krum iteration, so the same client is
    never selected twice), then applies a coordinate-wise trimmed mean
    over that candidate set -- trimming the f largest and f smallest
    values per coordinate among the theta candidates.

    Bulyan is designed to resist attacks that fool trimmed mean alone (by
    exploiting coordinate independence) while also resisting attacks that
    fool Krum alone (by exploiting the single-selection choice) --
    composing both defenses. Requires n >= 4f + 3; falls back to plain
    averaging (fail-safe) otherwise.
    """

    def __init__(self, num_byzantine: int, verbose: bool = True):
        self.f = num_byzantine
        self.verbose = verbose
        self.round_num = 0

    def __call__(self, updates: List[Dict], global_model: FederatedModel) -> Dict[str, torch.Tensor]:
        self.round_num += 1
        n = len(updates)
        f = self.f
        theta = n - 2 * f

        if n < 4 * f + 3:
            if self.verbose:
                print(f"  [Bulyan R{self.round_num}] n={n} too small for f={f} "
                      f"(need n >= 4f+3) -- falling back to plain average")
            return _plain_weighted_average(updates, global_model)

        global_flat = flatten_state_dict(global_model.get_weights())
        remaining = list(range(n))
        deltas_all = torch.stack([
            flatten_state_dict(u["weights"]) - global_flat for u in updates
        ])  # (n, D)

        selected_idx = []
        while len(selected_idx) < theta:
            m = len(remaining)
            sub_deltas = deltas_all[remaining]
            sq_norms = (sub_deltas ** 2).sum(dim=1)
            dist_sq = sq_norms.unsqueeze(0) + sq_norms.unsqueeze(1) - 2 * (sub_deltas @ sub_deltas.T)
            dist_sq.clamp_(min=0)

            num_neighbors = max(1, m - f - 2)
            scores = torch.zeros(m)
            for i in range(m):
                di = dist_sq[i].clone()
                di[i] = float("inf")
                k = min(num_neighbors, m - 1)
                nearest = torch.topk(di, k=k, largest=False).values
                scores[i] = nearest.sum()

            best_local = int(torch.argmin(scores).item())
            selected_idx.append(remaining[best_local])
            remaining.pop(best_local)

        self.last_selected_ids = [updates[i]["client_id"] for i in selected_idx]

        candidate_weight_flats = torch.stack([
            flatten_state_dict(updates[i]["weights"]) for i in selected_idx
        ])  # (theta, D)

        sorted_vals, _ = torch.sort(candidate_weight_flats, dim=0)
        trimmed = sorted_vals[f: theta - f]  # (theta - 2f, D)
        aggregated_flat = trimmed.mean(dim=0)

        if self.verbose:
            print(f"  [Bulyan R{self.round_num}] n={n}, f={f}, theta={theta}, "
                  f"candidates={self.last_selected_ids}, "
                  f"kept {theta - 2 * f}/{theta} per coordinate after trim")

        reference = global_model.get_weights()
        return unflatten_like(aggregated_flat, reference)

    @property
    def __name__(self):
        return f"Bulyan(f={self.f})"


# ------------------------------------------------------------------
# Shared helper
# ------------------------------------------------------------------

def _plain_weighted_average(updates: List[Dict], global_model: FederatedModel) -> Dict[str, torch.Tensor]:
    """Sample-weighted average, used as the terminal aggregator (after
    Krum/Bulyan selection) and as every class's fail-safe fallback."""
    total_samples = sum(u["num_samples"] for u in updates)
    global_dict = global_model.get_weights()

    out = {}
    for key in global_dict.keys():
        weighted_sum = torch.zeros_like(global_dict[key], dtype=torch.float32)
        for update in updates:
            weight = update["num_samples"] / total_samples
            # Client updates are CPU tensors; global model may be on CUDA.
            weighted_sum += update["weights"][key].float().to(weighted_sum.device) * weight
        out[key] = weighted_sum
    return out
