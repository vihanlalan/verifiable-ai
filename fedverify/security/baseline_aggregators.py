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
# CosDefense (Cosine Similarity Filtering)
# ------------------------------------------------------------------

class MeanDirectionCosineFilter:
    """
    Mean-Direction Cosine Filter: filters out updates whose cosine similarity
    to a robust population-consensus DIRECTION falls in the lower tail of
    that round's own similarity distribution, defending against
    direction-reversal and model-steering attacks.

    Naming note: this is NOT a reimplementation of the published CosDefense
    (Yaldiz, Zhang, Avestimehr, ICLR 2023 workshop, arXiv:2304.00160), which
    scores each client's LAST-LAYER update against the GLOBAL MODEL's
    last-layer weights and flags anomalously HIGH similarity (targeting
    constrain-and-scale attacks that mimic the global direction). This
    baseline instead scores each client's FULL update against a
    population-consensus direction and flags anomalously LOW similarity
    (targeting direction-reversal/steering attacks) -- a related but
    distinct mechanism. It is named accordingly to avoid misattributing
    results to the published algorithm.

    The reference direction is the mean of each client's unit-normalized
    delta (not a raw magnitude-weighted mean) -- see the self-masking fix
    note in __call__. The exclusion threshold is a dynamic lower Tukey-style
    fence on the round's own cosine-similarity distribution, not a fixed
    constant: an earlier version used a fixed `min_similarity=0.0` cutoff,
    which in practice almost never fires for high-dimensional neural network
    updates (nearly all clients, honest or malicious, have positive
    similarity to a consensus direction dominated by hundreds of thousands
    of largely-agreeing coordinates), making that version of the filter a
    near-total no-op -- confirmed empirically by its false-positive rate
    being exactly 0.0 across every condition it was evaluated on. The
    dynamic fence below reintroduces real, round-relative sensitivity.
    """

    def __init__(self, sensitivity: float = 1.5, verbose: bool = True):
        self.sensitivity = sensitivity
        self.verbose = verbose
        self.round_num = 0
        self.last_selected_ids: List[int] = []

    def __call__(self, updates: List[Dict], global_model: FederatedModel) -> Dict[str, torch.Tensor]:
        self.round_num += 1
        n = len(updates)
        if n < 2:
            return _plain_weighted_average(updates, global_model)

        global_flat = flatten_state_dict(global_model.get_weights())
        deltas = torch.stack([
            flatten_state_dict(u["weights"]) - global_flat for u in updates
        ])  # (n, D)

        norms = deltas.norm(dim=1).clamp_min(1e-12)

        # Reference direction: mean of each client's UNIT-normalized delta,
        # not the raw (magnitude-weighted) mean used previously. The plain
        # mean is dominated by whichever client has the largest raw norm --
        # a magnitude-boosted attacker (e.g. boost_factor=5) pulls the
        # reference direction toward itself, then scores highly similar to
        # a reference that is mostly itself, while honest clients (who
        # never inflated their own norm) look like the outliers relative to
        # that hijacked reference. This is the same self-masking failure
        # family fixed in spectral_filter.py's DW-SVD (see its module
        # docstring), here manifesting through the cosine-similarity
        # reference vector instead of a variance estimate. Normalizing each
        # direction to unit length before averaging caps every client's
        # (including the attacker's) contribution to the reference at the
        # same magnitude, removing the size-based hijack.
        unit_dirs = deltas / norms.unsqueeze(1)
        global_delta = unit_dirs.mean(dim=0)
        norm_global = global_delta.norm().clamp_min(1e-12)

        cos_sims = (deltas @ global_delta) / (norms * norm_global)

        # Dynamic lower fence: flag clients whose similarity is far BELOW
        # this round's own median, rather than comparing to a fixed
        # constant that ignores how tightly honest clients happen to
        # cluster in a given round.
        median_sim = torch.median(cos_sims)
        q1 = torch.quantile(cos_sims, 0.25)
        q3 = torch.quantile(cos_sims, 0.75)
        iqr = (q3 - q1).clamp_min(1e-6)
        lower_fence = median_sim - self.sensitivity * iqr

        selected_updates = []
        selected_ids = []
        for i, u in enumerate(updates):
            if cos_sims[i].item() >= lower_fence.item():
                selected_updates.append(u)
                selected_ids.append(u["client_id"])

        if len(selected_updates) == 0:
            if self.verbose:
                print(f"  [MeanDirCosine R{self.round_num}] All updates rejected -- using all (fail-safe)")
            selected_updates = updates
            selected_ids = [u["client_id"] for u in updates]

        self.last_selected_ids = selected_ids
        if self.verbose:
            print(f"\n  +- MeanDirectionCosineFilter(k={self.sensitivity}) -- Round {self.round_num} "
                  f"(fence={lower_fence.item():.4f}) ----------")
            for i, u in enumerate(updates):
                status = "OK SELECTED" if u["client_id"] in selected_ids else "DROPPED"
                print(f"  |  {u['client_id']:<10} cos_sim={cos_sims[i].item():<10.4f} {status}")
            print(f"  +-------------------------------------------------------------\n")

        return _plain_weighted_average(selected_updates, global_model)

    @property
    def __name__(self):
        return f"MeanDirectionCosineFilter(k={self.sensitivity})"


# ------------------------------------------------------------------
# FLTrust (Cao, Fang, Liu, Jia, Gong, NDSS 2021)
# ------------------------------------------------------------------

class FLTrustAggregator:
    """
    FLTrust (Cao et al., NDSS 2021): the server holds a small, clean "root"
    dataset (assumed free of Byzantine influence -- a standard FLTrust
    assumption, not something this paper's other defenses require) and
    trains its own reference update g0 from the current global weights each
    round using the exact same local-training path clients use. Each
    client's update g_i is then trust-scored by the ReLU-clipped cosine
    similarity to g0 (so a client whose update points in a substantially
    different direction than the server's own trusted update contributes
    nothing, while negative contributions are excluded rather than merely
    down-weighted), and rescaled to g0's own magnitude before averaging --
    which normalizes away pure magnitude-scaling attacks (e.g. this
    benchmark's gradient_boosting/backdoor boost factors) without requiring
    any distributional assumption about the OTHER clients' updates, unlike
    Krum/Trimmed-Mean/Bulyan/spectral methods.

    Root dataset: a small (root_size samples), fixed, randomly-sampled
    subset of the same EMNIST-digits training pool used to build client
    partitions (see run_baseline_comparison.py's get_root_dataset). This
    benchmark does not enforce disjointness from client partitions --
    FLTrust's mechanism relies on the root set being clean and
    representative, not on index-level disjointness from clients' data --
    but this is disclosed here as a simplification relative to a real
    deployment, where the root set would typically be curated
    server-side data no client ever saw.
    """

    def __init__(self, root_loader, lr: float, local_epochs: int, device, verbose: bool = True):
        self.root_loader = root_loader
        self.lr = lr
        self.local_epochs = local_epochs
        self.device = device
        self.verbose = verbose
        self.round_num = 0
        self.last_trust_scores = None
        self.last_client_ids = None

    def __call__(self, updates: List[Dict], global_model: FederatedModel) -> Dict[str, torch.Tensor]:
        self.round_num += 1
        from fedverify.core.client import FederatedClient

        global_weights = global_model.get_weights()
        global_flat = flatten_state_dict(global_weights)

        # Train the server's own trusted reference update g0 on the root
        # dataset, via the identical train_round() path every client uses.
        root_model = global_model.clone()
        root_client = FederatedClient(client_id=-1, dataloader=self.root_loader,
                                       fed_model=root_model, enable_zkp=False)
        root_result = root_client.train(global_weights, self.local_epochs, self.lr)
        g0 = flatten_state_dict(root_result["weights"]) - global_flat
        g0_norm = g0.norm().clamp_min(1e-12)

        deltas = torch.stack([
            flatten_state_dict(u["weights"]) - global_flat for u in updates
        ])  # (n, D)
        norms = deltas.norm(dim=1).clamp_min(1e-12)

        cos_sims = (deltas @ g0) / (norms * g0_norm)
        trust_scores = torch.relu(cos_sims)
        self.last_trust_scores = trust_scores.detach().cpu()
        self.last_client_ids = [u["client_id"] for u in updates]

        total_trust = trust_scores.sum()
        if total_trust.item() <= 1e-12:
            if self.verbose:
                print(f"  [FLTrust R{self.round_num}] All trust scores zero -- no update this round (fail-safe: keep global weights)")
            return global_weights

        # Rescale every update to g0's own magnitude before averaging, so a
        # magnitude-boosted attacker's inflated norm cannot dominate the
        # weighted sum even if its direction happens to correlate with g0.
        normalized_deltas = deltas * (g0_norm / norms).unsqueeze(1)
        aggregated_delta = (trust_scores.unsqueeze(1) * normalized_deltas).sum(dim=0) / total_trust

        if self.verbose:
            print(f"\n  +- FLTrust -- Round {self.round_num} ----------")
            for i, u in enumerate(updates):
                print(f"  |  {u['client_id']:<10} cos_sim={cos_sims[i].item():<10.4f} "
                      f"trust={trust_scores[i].item():<10.4f}")
            print(f"  +-------------------------------------------------------------\n")

        new_flat = global_flat + aggregated_delta
        return unflatten_like(new_flat, global_weights)

    @property
    def __name__(self):
        return "FLTrust"


# ------------------------------------------------------------------
# Standard SVD + MAD (the PRE-whitening spectral filter, kept as an
# explicit baseline once SpectralFilter itself became DW-SVD)
# ------------------------------------------------------------------

class StandardSVDAggregator:
    """
    Plain SVD + median-absolute-deviation spectral filter -- no covariance
    whitening, no heterogeneity discount. This is what
    fedverify/security/spectral_filter.py implemented before it was
    upgraded to Distribution-Whitened SVD (DW-SVD); kept here verbatim as
    the "Standard SVD" baseline DW-SVD is benchmarked against in Benchmark
    2, since overwriting the original implementation in place would have
    left no distinct un-whitened baseline to compare to.
    """

    def __init__(self, sensitivity: float = 2.0, min_clients: int = 2, verbose: bool = True):
        self.sensitivity = sensitivity
        self.min_clients = min_clients
        self.verbose = verbose
        self.round_num = 0
        self.last_flagged_ids: List[int] = []
        self.last_scores = None

    def __call__(self, updates: List[Dict], global_model: FederatedModel) -> Dict[str, torch.Tensor]:
        self.round_num += 1
        self.last_flagged_ids = []
        n_clients = len(updates)
        if n_clients <= self.min_clients:
            return _plain_weighted_average(updates, global_model)

        global_flat = flatten_state_dict(global_model.get_weights())
        deltas = torch.stack([flatten_state_dict(u["weights"]) - global_flat for u in updates])
        centered = deltas - deltas.mean(dim=0, keepdim=True)

        try:
            _, _, Vt = torch.linalg.svd(centered, full_matrices=False)
            top_eigenvector = Vt[0]
        except Exception:
            return _plain_weighted_average(updates, global_model)

        scores = torch.abs(centered @ top_eigenvector)
        median_score = torch.median(scores)
        mad = torch.median(torch.abs(scores - median_score))
        mad_scaled = 1.4826 * mad
        threshold = median_score + self.sensitivity * mad_scaled

        flagged_ids, safe_updates = [], []
        for i, update in enumerate(updates):
            if scores[i] > threshold:
                flagged_ids.append(update["client_id"])
            else:
                safe_updates.append(update)

        if len(safe_updates) < self.min_clients:
            self.last_flagged_ids = flagged_ids
            self.last_scores = scores.detach().cpu()
            return _plain_weighted_average(updates, global_model)

        self.last_flagged_ids = flagged_ids
        self.last_scores = scores.detach().cpu()
        return _plain_weighted_average(safe_updates, global_model)

    @property
    def __name__(self):
        return f"StandardSVD(k={self.sensitivity})"


# ------------------------------------------------------------------
# Shared helper
# ------------------------------------------------------------------

def _plain_weighted_average(updates: List[Dict], global_model: FederatedModel) -> Dict[str, torch.Tensor]:
    """Sample-weighted average, used as the terminal aggregator (after
    Krum/Bulyan/CosDefense selection) and as every class's fail-safe fallback."""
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

