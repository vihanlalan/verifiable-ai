"""
fedverify/security/spectral_filter.py

Distribution-Whitened Spectral Scoring (DW-SVD) -- Novelty 2 of the
FedVerify 2.0 blueprint, replacing the plain SVD + median-absolute-deviation
detector that used to live here.

The problem with the old detector: a single global threshold on
|centered_delta . top_singular_vector| conflates two different sources of
deviation -- an honest client whose LOCAL DATA DISTRIBUTION is unusual
(e.g. a FEMNIST writer with atypical handwriting, producing a naturally
large-norm but harmless update) and a client whose update is DIRECTIONALLY
anomalous because it is adversarial. Under real non-IID client
heterogeneity this conflation produces false positives on honest clients
(exactly the failure mode noted in this repo's own README/FPR study).

DW-SVD (blueprint Sec. II, Novelty 2) fixes this with two changes:

  1. Covariance whitening: each coordinate of the centered update matrix is
     rescaled by its own robust scale estimate -- median absolute deviation
     (MAD), not the naive mean-based standard deviation -- before the SVD.
     This equalizes the influence of high-natural-variance coordinates
     (which honest heterogeneous clients disagree on for benign reasons)
     against low-variance coordinates (where any disagreement is more
     likely to be adversarial), rather than letting a handful of
     high-variance coordinates dominate the projection. Centering is
     likewise done with the coordinate-wise median rather than the mean.
     Both choices are deliberate: a mean/variance-based estimator is
     non-robust (0% breakdown point) and can be dragged toward a single
     large-magnitude poisoned update, causing it to partially whiten away
     its own outlying signal (self-masking) -- MAD/median (~40% breakdown
     at n=5 clients) resist this.
  2. A heterogeneity discount: a client's whitened-subspace-incoherence
     score is divided by (1 + beta * ||g_i - mu|| / median(||g_k - mu||)),
     so a client whose RAW update is naturally far from the mean (large
     honest heterogeneity) needs a proportionally larger whitened-subspace
     projection before being flagged -- directly targeting the false-
     positive mechanism above.

Thresholding is a dynamic IQR rule (median + k * IQR) rather than a fixed
z-score, matching the blueprint's Sec. II.4.

References:
  - Blanchard et al., "Machine Learning with Adversaries: Byzantine
    Tolerant Gradient Descent", NeurIPS 2017
  - Rousseeuw & Croux, "Alternatives to the Median Absolute Deviation", 1993
  - FedVerify 2.0 blueprint, Novelty 2 (Distribution-Whitened Spectral
    Scoring)
"""

import hashlib

import torch
from typing import List, Dict, Callable, Optional
from fedverify.core.model_registry import FederatedModel
from fedverify.core.server import weighted_fedavg


class SpectralFilter:
    """
    Distribution-whitened spectral anomaly detector that wraps a base
    aggregation function.

    Acts as middleware in the federated pipeline:
        client updates -> SpectralFilter -> weighted_fedavg -> aggregated weights

    Usage:
        spectral_fn = SpectralFilter(
            base_aggregation_fn = weighted_fedavg,
            sensitivity         = 1.5,   # IQR multiplier
            beta                = 0.5,   # heterogeneity discount strength
        )
        server = FederatedServer(
            ...,
            aggregation_fn = spectral_fn,
        )

    The server itself is unchanged -- the defense is injected, not embedded.
    """

    def __init__(
        self,
        base_aggregation_fn: Callable = None,
        sensitivity: float = 1.5,
        beta: float = 0.5,
        eps: float = 1e-8,
        min_clients: int = 2,
        verbose: bool = True,
    ):
        """
        Args:
            base_aggregation_fn : downstream aggregator (default: weighted_fedavg)
            sensitivity         : k in threshold = median(S) + k x IQR(S).
                                  Lower = more aggressive filtering. 1.5 is
                                  the standard Tukey-fence default.
            beta                : strength of the heterogeneity discount --
                                  0 disables it (reduces to un-discounted
                                  whitened subspace scoring); larger values
                                  give more benefit-of-the-doubt to clients
                                  with naturally large update norms.
            eps                 : numerical floor added to variances/norms.
            min_clients         : minimum number of clients that must survive
                                  filtering. If fewer would remain, no filtering
                                  is applied (fail-safe to prevent total dropout).
            verbose             : print per-round filtering decisions
        """
        self.base_fn      = base_aggregation_fn or weighted_fedavg
        self.sensitivity  = sensitivity
        self.beta         = beta
        self.eps          = eps
        self.min_clients  = min_clients
        self.verbose      = verbose
        self.round_num    = 0
        self.last_flagged_ids = []
        self.last_scores = None
        self.last_mu = None
        self.last_inv_std = None
        self.last_v1 = None
        self.last_median_raw_norm = None
        self.last_threshold = None

    def __call__(
        self,
        updates: List[Dict],
        global_model: FederatedModel,
    ) -> Dict[str, torch.Tensor]:
        """
        Callable interface matching the aggregation_fn signature.

        Args:
            updates      : list of client update dicts (from FederatedClient.train())
            global_model : the current global FederatedModel

        Returns:
            Aggregated state dict from the base aggregation function,
            with poisoned clients removed.
        """
        self.round_num += 1
        self.last_flagged_ids = []
        self.last_scores = None
        self.last_threshold = None
        n_clients = len(updates)

        if n_clients <= self.min_clients:
            if self.verbose:
                print(f"  [SpectralFilter R{self.round_num}] "
                      f"Only {n_clients} clients -- skipping filter")
            return self.base_fn(updates, global_model)

        # ----------------------------------------------------------
        # Step 1: update deltas (N x D) and centering
        # ----------------------------------------------------------
        global_flat = self._flatten_state_dict(global_model.get_weights())
        deltas = torch.stack([
            self._flatten_state_dict(u["weights"]) - global_flat for u in updates
        ])  # (N, D)

        # Robust (median) centering rather than the mean: with few clients,
        # a large-magnitude poisoned update (e.g. a scaled/boosted backdoor)
        # can drag a mean-based center toward itself, partially masking its
        # own deviation. The coordinate-wise median has a much higher
        # breakdown point (~floor((n-1)/2)/n, e.g. 40% at n=5 vs 0% for the
        # mean) so a single such outlier cannot move it far.
        mu = deltas.median(dim=0, keepdim=True).values
        M = deltas - mu  # centered deltas

        # ----------------------------------------------------------
        # Step 2: covariance whitening (per-coordinate), via a robust scale
        # ----------------------------------------------------------
        # Median Absolute Deviation (scaled by 1.4826 for consistency with
        # the standard deviation under normality) in place of the naive
        # mean-based variance (Rousseeuw & Croux 1993, cited above). The
        # naive variance is non-robust (0% breakdown point): a single
        # large-boost poisoned client inflates var() on exactly the
        # coordinates it attacks, shrinking inv_std there and whitening its
        # OWN outlying value back down to looking ordinary -- a
        # self-masking failure mode that let large boost_factor attacks
        # evade detection deterministically. MAD's ~40% breakdown point at
        # n=5 resists this.
        mad = M.abs().median(dim=0).values  # (D,)
        robust_scale = 1.4826 * mad
        inv_std = torch.rsqrt(robust_scale ** 2 + self.eps)
        M_tilde = M * inv_std.unsqueeze(0)  # (N, D), whitened

        # ----------------------------------------------------------
        # Step 3: dominant whitened direction via SVD
        # ----------------------------------------------------------
        try:
            _, _, Vt = torch.linalg.svd(M_tilde, full_matrices=False)
            v1 = Vt[0]  # top-1 right singular vector of the whitened matrix
        except Exception as e:
            if self.verbose:
                print(f"  [SpectralFilter R{self.round_num}] "
                      f"SVD failed ({e}) -- skipping filter")
            return self.base_fn(updates, global_model)

        # ----------------------------------------------------------
        # Step 4: distribution-whitened spectral score + heterogeneity discount
        # ----------------------------------------------------------
        proj = M_tilde @ v1                      # (N,)
        whitened_norms = M_tilde.norm(dim=1)      # (N,)
        raw_score = (proj ** 2) / (whitened_norms + self.eps)

        raw_norms = M.norm(dim=1)                 # ||g_i - mu||_2, unwhitened
        median_norm = torch.median(raw_norms)
        discount = 1.0 + self.beta * (raw_norms / (median_norm + self.eps))
        scores = raw_score / discount

        # ----------------------------------------------------------
        # Step 5: dynamic IQR threshold
        # ----------------------------------------------------------
        median_score = torch.median(scores)
        q1 = torch.quantile(scores, 0.25)
        q3 = torch.quantile(scores, 0.75)
        iqr = q3 - q1
        threshold = median_score + self.sensitivity * iqr

        # Exposed for a white-box adaptive attacker (see
        # fedverify/core/adaptive_attackers.py's SubspaceAwareMaliciousClient)
        # to read the defense's actual internal state from the previous
        # round -- the strongest, most literal reading of "full knowledge of
        # Sigma_diag", not merely an attacker-side estimate of it.
        self.last_mu = mu.squeeze(0).detach().cpu()
        self.last_inv_std = inv_std.detach().cpu()
        self.last_v1 = v1.detach().cpu()
        self.last_median_raw_norm = float(median_norm)
        self.last_threshold = float(threshold)

        # ----------------------------------------------------------
        # Step 6: filter -- identify and drop anomalous clients
        # ----------------------------------------------------------
        flagged_ids = []
        safe_updates = []

        for i, update in enumerate(updates):
            if scores[i] > threshold:
                flagged_ids.append(update["client_id"])
            else:
                safe_updates.append(update)

        if len(safe_updates) < self.min_clients:
            if self.verbose:
                print(f"  [SpectralFilter R{self.round_num}] "
                      f"Would drop too many clients ({len(flagged_ids)}/{n_clients}) "
                      f"-- skipping filter (fail-safe)")
            self.last_flagged_ids = flagged_ids
            self.last_scores = scores.detach().cpu()
            return self.base_fn(updates, global_model)

        self.last_flagged_ids = flagged_ids
        self.last_scores = scores.detach().cpu()

        if self.verbose:
            self._print_round_log(scores, threshold, flagged_ids, updates)

        return self.base_fn(safe_updates, global_model)

    def round_certificate(self) -> Optional[str]:
        """SHA-256 over the exact statistics behind the last round's
        exclusion decision (mu, whitening inv_std, top singular vector v1,
        per-client scores, threshold). Logging this per round lets anyone
        holding the same client updates recompute the decision and check it
        against the record -- it narrows, but does not close, the Tier-2
        trust gap: the contract still does not re-run the SVD itself.
        Returns None if the last round did not reach the spectral stage."""
        parts = [self.last_mu, self.last_inv_std, self.last_v1, self.last_scores]
        if any(t is None for t in parts) or self.last_threshold is None:
            return None
        h = hashlib.sha256()
        for t in parts:
            h.update(t.detach().cpu().float().contiguous().numpy().tobytes())
        h.update(repr(float(self.last_threshold)).encode())
        h.update(repr(sorted(int(i) for i in self.last_flagged_ids)).encode())
        return h.hexdigest()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Flattens a state dict into a single 1D float tensor."""
        return torch.cat([
            v.cpu().float().flatten()
            for v in state_dict.values()
        ])

    def _print_round_log(
        self,
        scores: torch.Tensor,
        threshold: float,
        flagged_ids: List[int],
        updates: List[Dict],
    ):
        """Pretty-prints the per-round filtering decision."""
        print(f"\n  +- SpectralFilter (DW-SVD) -- Round {self.round_num} ------------------")
        print(f"  |  Threshold : {threshold:.4f}")
        print(f"  |  {'Client':<10} {'Score':<12} {'Status':<10}")
        print(f"  |  {'-'*32}")
        for i, update in enumerate(updates):
            cid    = update["client_id"]
            score  = scores[i].item()
            status = "FAIL DROPPED" if cid in flagged_ids else "OK passed"
            print(f"  |  {cid:<10} {score:<12.4f} {status}")
        if flagged_ids:
            print(f"  |  Flagged clients: {flagged_ids}")
        else:
            print(f"  |  All clients passed")
        print(f"  +--------------------------------------------\n")

    @property
    def __name__(self):
        """Allows FederatedServer to print the aggregation function name."""
        return f"SpectralFilter(DW-SVD,k={self.sensitivity},beta={self.beta}) -> {self.base_fn.__name__}"
