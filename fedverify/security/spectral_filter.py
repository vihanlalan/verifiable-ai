"""
fedverify/security/spectral_filter.py

SVD-Based Spectral Defense -- Phase 2 middleware for the federated pipeline.

This module implements the Layer 1 defense: detecting and filtering
poisoning attacks by analyzing client weight updates in the spectral domain.

Theory:
  Honest clients converge toward similar gradient directions because
  they are all optimizing the same loss function on (different partitions
  of) the same data distribution. A poisoning client optimizes a
  *different* objective (corrupted labels), producing an update that
  is a statistical outlier in the weight space.

  SVD of the centered update matrix reveals the principal direction of
  variance. Poisoned updates project anomalously onto this direction,
  making them identifiable via a robust threshold.

Algorithm:
  1. Compute update deltas: delta? = w?_local ? w_global  (flat vectors)
  2. Stack into matrix U ? R^{NxD}
  3. Center: U_c = U ? mean(U)
  4. SVD ? top-1 right singular vector v1
  5. Score each client: s? = |delta?_centered ? v1|
  6. Threshold: median(s) + k x MAD(s)  (robust to outlier pollution)
  7. Drop clients exceeding threshold
  8. Pass survivors to weighted_fedavg

References:
  - Blanchard et al., "Machine Learning with Adversaries: Byzantine Tolerant
    Gradient Descent", NeurIPS 2017
  - Li et al., "Spectral Anomaly Detection for Federated Learning", 2020
  - Rousseeuw & Croux, "Alternatives to the Median Absolute Deviation", 1993
"""

import torch
import numpy as np
from typing import List, Dict, Callable, Optional
from fedverify.core.model_registry import FederatedModel
from fedverify.core.server import weighted_fedavg


class SpectralFilter:
    """
    Spectral anomaly detector that wraps a base aggregation function.

    Acts as middleware in the federated pipeline:
        client updates ? SpectralFilter ? weighted_fedavg ? aggregated weights

    Usage:
        spectral_fn = SpectralFilter(
            base_aggregation_fn = weighted_fedavg,
            sensitivity         = 2.0,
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
        sensitivity: float = 2.0,
        min_clients: int = 2,
        verbose: bool = True,
    ):
        """
        Args:
            base_aggregation_fn : downstream aggregator (default: weighted_fedavg)
            sensitivity         : k in threshold = median + k x MAD.
                                  Lower = more aggressive filtering.
                                  2.0 is a good default for moderate attacks.
            min_clients         : minimum number of clients that must survive
                                  filtering. If fewer would remain, no filtering
                                  is applied (fail-safe to prevent total dropout).
            verbose             : print per-round filtering decisions
        """
        self.base_fn      = base_aggregation_fn or weighted_fedavg
        self.sensitivity  = sensitivity
        self.min_clients  = min_clients
        self.verbose      = verbose
        self.round_num    = 0
        self.last_flagged_ids = []
        self.last_scores = None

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
        n_clients = len(updates)

        if n_clients <= self.min_clients:
            # Not enough clients to meaningfully filter
            if self.verbose:
                print(f"  [SpectralFilter R{self.round_num}] "
                      f"Only {n_clients} clients -- skipping filter")
            return self.base_fn(updates, global_model)

        # ----------------------------------------------------------
        # Step 1: Compute update deltas (flat vectors)
        # ----------------------------------------------------------
        global_flat = self._flatten_state_dict(global_model.get_weights())

        deltas = []
        for update in updates:
            local_flat = self._flatten_state_dict(update["weights"])
            delta = local_flat - global_flat
            deltas.append(delta)

        # Stack into N x D matrix
        delta_matrix = torch.stack(deltas)  # shape: (N, D)

        # ----------------------------------------------------------
        # Step 2: Center the update matrix
        # ----------------------------------------------------------
        mean_delta = delta_matrix.mean(dim=0, keepdim=True)
        centered = delta_matrix - mean_delta

        # ----------------------------------------------------------
        # Step 3: SVD -- extract top principal direction
        # ----------------------------------------------------------
        # For N << D (typical: 5 clients, millions of params),
        # compute SVD on the NxN gram matrix for efficiency
        try:
            U, S, Vt = torch.linalg.svd(centered, full_matrices=False)
            top_eigenvector = Vt[0]  # top-1 right singular vector
        except Exception as e:
            if self.verbose:
                print(f"  [SpectralFilter R{self.round_num}] "
                      f"SVD failed ({e}) -- skipping filter")
            return self.base_fn(updates, global_model)

        # ----------------------------------------------------------
        # Step 4: Score each client by projection onto top eigenvector
        # ----------------------------------------------------------
        scores = torch.abs(centered @ top_eigenvector)  # shape: (N,)

        # ----------------------------------------------------------
        # Step 5: Robust dynamic threshold (median + k x MAD)
        # ----------------------------------------------------------
        median_score = torch.median(scores)
        mad = torch.median(torch.abs(scores - median_score))
        # Scale MAD to be consistent with standard deviation for normal data
        mad_scaled = 1.4826 * mad
        threshold = median_score + self.sensitivity * mad_scaled

        # ----------------------------------------------------------
        # Step 6: Filter -- identify and drop anomalous clients
        # ----------------------------------------------------------
        flagged_ids = []
        safe_updates = []

        for i, update in enumerate(updates):
            if scores[i] > threshold:
                flagged_ids.append(update["client_id"])
            else:
                safe_updates.append(update)

        # Fail-safe: if too many clients would be dropped, skip filtering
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

        # ----------------------------------------------------------
        # Step 7: Log and hand off to base aggregator
        # ----------------------------------------------------------
        if self.verbose:
            self._print_round_log(scores, threshold, flagged_ids, updates)

        return self.base_fn(safe_updates, global_model)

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
        print(f"\n  +- SpectralFilter -- Round {self.round_num} ------------------")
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
        return f"SpectralFilter(k={self.sensitivity}) ? {self.base_fn.__name__}"
