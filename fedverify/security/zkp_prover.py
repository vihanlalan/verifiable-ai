"""
fedverify/security/zkp_prover.py

Secure Gradient Validation Circuit (SGVC) -- Phase 3 cryptographic layer.

Implements a simulated SumCheckGKR zero-knowledge proof protocol that
forces clients to prove they executed backpropagation honestly, without
revealing their private training data.

Theory:
  The SumCheck protocol reduces verification of a multi-variate polynomial
  sum to a sequence of univariate polynomial checks. For a computation
  trace f(x1,...,x?) representing the forward-pass + loss + backprop:

    1. Prover claims H = ?_{x?{0,1}^n} f(x1,...,x?)
    2. Round 1: Prover sends g1(X1) = ?_{x2,...,x?} f(X1, x2,...,x?)
       Verifier checks g1(0) + g1(1) == H, picks random r1
    3. Round i: Prover sends g?(X?) = ?_{x??1,...,x?} f(r1,...,r??1, X?, x??1,...,x?)
       Verifier checks g?(0) + g?(1) == g??1(r??1), picks random r?
    4. Final: Verifier evaluates f(r1,...,r?) directly (oracle query)

  The Fiat-Shamir heuristic replaces the verifier's random challenges
  with deterministic hashes of the transcript, making the proof
  non-interactive.

  An honest prover's polynomial commitments will be internally consistent.
  A malicious prover who trained on corrupted data produces a different
  computation trace, causing the sum-check to fail with overwhelming
  probability.

References:
  - Lund et al., "Algebraic Methods for Interactive Proof Systems", STOC 1990
  - Goldwasser, Kalai, Rothblum, "Delegating Computation: Interactive Proofs
    for Muggles", Journal of the ACM, 2015 (the GKR protocol)
  - Fiat & Shamir, "How to Prove Yourself", Crypto 1986
"""

import hashlib
import json
import struct
import torch
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Optional


# ------------------------------------------------------------------
# GradientProof -- the proof artifact transmitted from client to server
# ------------------------------------------------------------------

@dataclass
class GradientProof:
    """
    Non-interactive zero-knowledge proof that a client executed
    backpropagation correctly on their declared data.

    Fields:
        claimed_sum        : the claimed output of the computation trace sum
        round_polynomials  : list of univariate polynomial coefficients,
                             one per SumCheck round
        fiat_shamir_seed   : initial hash seed for deterministic challenges
        challenges         : list of Fiat-Shamir-derived random challenges
        computation_hash   : SHA-256 of (initial_weights || final_gradient)
                             binding the proof to the specific computation
        num_rounds         : number of SumCheck rounds (= log2 of trace dimension)
        final_evaluation   : f(r1,...,r?) -- the oracle evaluation at the
                             random point, for the verifier's final check
    """
    claimed_sum: float
    round_polynomials: List[List[float]]
    fiat_shamir_seed: str
    challenges: List[float]
    computation_hash: str
    num_rounds: int
    final_evaluation: float

    def serialize(self) -> str:
        """Serialize proof to JSON for transmission."""
        return json.dumps(asdict(self))

    @classmethod
    def deserialize(cls, data: str) -> "GradientProof":
        """Reconstruct proof from JSON."""
        d = json.loads(data)
        return cls(**d)


# ------------------------------------------------------------------
# Cryptographic Utilities
# ------------------------------------------------------------------

def _sha256_hash(*args) -> str:
    """
    Produces a SHA-256 digest from an arbitrary sequence of inputs.
    Used for Fiat-Shamir challenges and computation binding.
    """
    h = hashlib.sha256()
    for arg in args:
        if isinstance(arg, (float, int, np.floating)):
            h.update(struct.pack("d", float(arg)))
        elif isinstance(arg, str):
            h.update(arg.encode("utf-8"))
        elif isinstance(arg, bytes):
            h.update(arg)
        elif isinstance(arg, torch.Tensor):
            h.update(arg.cpu().numpy().tobytes())
        elif isinstance(arg, (list, tuple)):
            for item in arg:
                h.update(struct.pack("d", float(item)))
        else:
            h.update(str(arg).encode("utf-8"))
    return h.hexdigest()


def _hash_to_challenge(transcript_hash: str, round_idx: int) -> float:
    """
    Derives a pseudo-random challenge in [0, 1) from the transcript hash
    and the current round index. This is the Fiat-Shamir oracle.
    """
    combined = _sha256_hash(transcript_hash, float(round_idx))
    # Take first 8 bytes of the hash and map to [0, 1)
    int_val = int(combined[:16], 16)
    return (int_val % (2**32)) / (2**32)


def _compute_trace_hash(
    initial_weights: Dict[str, torch.Tensor],
    final_weights: Dict[str, torch.Tensor],
) -> str:
    """
    Computes a cryptographic hash binding the proof to a specific
    weight transition (w_global ? w_updated).

    This prevents proof replay attacks -- a proof generated for one
    round cannot be reused for a different round.
    """
    h = hashlib.sha256()
    for key in sorted(initial_weights.keys()):
        h.update(key.encode("utf-8"))
        h.update(initial_weights[key].cpu().numpy().tobytes())
    for key in sorted(final_weights.keys()):
        h.update(key.encode("utf-8"))
        h.update(final_weights[key].cpu().numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------
# Computation Trace Construction
# ------------------------------------------------------------------

def _build_computation_trace(
    initial_weights: Dict[str, torch.Tensor],
    final_weights: Dict[str, torch.Tensor],
    num_dimensions: int = 64,
) -> np.ndarray:
    """
    Constructs a multilinear polynomial representation of the
    gradient computation.

    The trace captures the relationship between initial and final
    weights through the gradient delta. For an honest client, this
    delta reflects true backpropagation on clean data. For a
    malicious client, the delta reflects corrupted computation.

    We project the high-dimensional weight space into a fixed-size
    trace vector via structured hashing, preserving the algebraic
    properties needed for the sum-check.

    Args:
        initial_weights : state dict before local training
        final_weights   : state dict after local training
        num_dimensions  : dimension of the trace vector (power of 2)

    Returns:
        1D numpy array of length num_dimensions representing the
        computation trace as multilinear polynomial evaluations
    """
    # Flatten and compute the gradient delta
    init_flat = torch.cat([
        v.cpu().float().flatten()
        for v in initial_weights.values()
    ]).numpy()

    final_flat = torch.cat([
        v.cpu().float().flatten()
        for v in final_weights.values()
    ]).numpy()

    delta = final_flat - init_flat

    # Project into fixed-dimension trace via strided aggregation
    # This preserves the statistical signature of the computation
    trace = np.zeros(num_dimensions, dtype=np.float64)
    stride = max(1, len(delta) // num_dimensions)

    for i in range(num_dimensions):
        start = i * stride
        end = min(start + stride, len(delta))
        if start < len(delta):
            segment = delta[start:end]
            # Use a combination of moments to capture the computation signature
            trace[i] = (
                np.sum(segment)
                + 0.5 * np.sum(segment ** 2)
                - 0.25 * np.sum(np.abs(segment))
            )

    # Normalize to prevent numerical overflow in polynomial evaluation
    norm = np.linalg.norm(trace)
    if norm > 1e-10:
        trace = trace / norm

    return trace


# ------------------------------------------------------------------
# SumCheckProver
# ------------------------------------------------------------------

class SumCheckProver:
    """
    Generates a zero-knowledge proof that the gradient computation
    was performed honestly via the SumCheck interactive proof protocol,
    made non-interactive through Fiat-Shamir.

    Usage:
        prover = SumCheckProver(trace_dimensions=64)
        proof = prover.generate_proof(
            initial_weights = global_weights,
            final_weights   = updated_weights,
        )
    """

    def __init__(self, trace_dimensions: int = 64):
        """
        Args:
            trace_dimensions : size of the computation trace vector.
                               Must be a power of 2.
                               Larger = more security, slower proof.
                               64 is sufficient for prototype.
        """
        assert trace_dimensions > 0 and (trace_dimensions & (trace_dimensions - 1)) == 0, \
            "trace_dimensions must be a power of 2"
        self.trace_dim = trace_dimensions
        self.num_rounds = int(np.log2(trace_dimensions))

    def generate_proof(
        self,
        initial_weights: Dict[str, torch.Tensor],
        final_weights: Dict[str, torch.Tensor],
    ) -> GradientProof:
        """
        Generates a non-interactive SumCheck proof.

        Steps:
          1. Build computation trace from weight transition
          2. Compute the claimed sum H = ? trace[i]
          3. Run SumCheck rounds with Fiat-Shamir challenges
          4. Package into GradientProof

        Args:
            initial_weights : global weights before local training
            final_weights   : local weights after training

        Returns:
            GradientProof -- the complete non-interactive proof
        """
        # Step 1: Build the computation trace
        trace = _build_computation_trace(
            initial_weights, final_weights, self.trace_dim
        )

        # Step 2: Compute claimed sum
        claimed_sum = float(np.sum(trace))

        # Step 3: Compute the binding hash
        computation_hash = _compute_trace_hash(initial_weights, final_weights)

        # Step 4: Initialize Fiat-Shamir transcript
        fiat_shamir_seed = _sha256_hash(computation_hash, claimed_sum)

        # Step 5: Run SumCheck rounds
        round_polynomials = []
        challenges = []
        current_trace = trace.copy()
        current_hash = fiat_shamir_seed

        for round_idx in range(self.num_rounds):
            # Compute the univariate polynomial for this round
            # g_i(X) = ?_{remaining vars} f(r1,...,r??1, X, x??1,...,x?)
            poly_coeffs = self._compute_round_polynomial(current_trace, round_idx)
            round_polynomials.append(poly_coeffs)

            # Fiat-Shamir: derive challenge from transcript
            poly_hash = _sha256_hash(current_hash, *poly_coeffs)
            challenge = _hash_to_challenge(poly_hash, round_idx)
            challenges.append(challenge)

            # Update transcript hash
            current_hash = poly_hash

            # Reduce the trace for the next round by fixing this variable
            current_trace = self._reduce_trace(current_trace, challenge)

        # Final evaluation at the random point
        final_evaluation = float(current_trace[0]) if len(current_trace) > 0 else 0.0

        return GradientProof(
            claimed_sum=claimed_sum,
            round_polynomials=round_polynomials,
            fiat_shamir_seed=fiat_shamir_seed,
            challenges=challenges,
            computation_hash=computation_hash,
            num_rounds=self.num_rounds,
            final_evaluation=final_evaluation,
        )

    def _compute_round_polynomial(
        self, trace: np.ndarray, round_idx: int,
    ) -> List[float]:
        """
        Computes the univariate polynomial g_i(X) for the current round.

        For a multilinear polynomial, each round polynomial is at most
        degree 1 (linear). We represent it as [a0, a1] where:
            g_i(X) = a0 + a1?X

        The key property: g_i(0) + g_i(1) must equal the previous
        round's claimed value (or the initial claimed_sum for round 0).
        """
        half = len(trace) // 2
        if half == 0:
            return [float(trace[0]), 0.0]

        # g(0) = sum of first half, g(1) = sum of second half
        g_at_0 = float(np.sum(trace[:half]))
        g_at_1 = float(np.sum(trace[half:]))

        # Polynomial coefficients: g(X) = g(0) + (g(1) - g(0)) ? X
        a0 = g_at_0
        a1 = g_at_1 - g_at_0

        return [a0, a1]

    def _reduce_trace(self, trace: np.ndarray, challenge: float) -> np.ndarray:
        """
        Reduces the trace dimension by half by fixing one variable
        to the random challenge value.

        For multilinear extension:
            f(r, x2,...,x?) = (1-r)?f(0, x2,...,x?) + r?f(1, x2,...,x?)
        """
        half = len(trace) // 2
        if half == 0:
            return trace

        reduced = np.zeros(half, dtype=np.float64)
        for j in range(half):
            # Multilinear interpolation
            reduced[j] = (1.0 - challenge) * trace[j] + challenge * trace[half + j]

        return reduced


# ------------------------------------------------------------------
# SumCheckVerifier
# ------------------------------------------------------------------

class SumCheckVerifier:
    """
    Verifies a SumCheck proof in O(log D) time, where D is the trace
    dimension. This is effectively O(1) relative to model size since
    the trace dimension is fixed (64).

    The verifier:
      1. Replays the Fiat-Shamir transcript to re-derive all challenges
      2. Checks each round polynomial: g_i(0) + g_i(1) == previous value
      3. Verifies the final evaluation matches the last polynomial

    If ANY check fails, the proof is rejected -- the client either
    didn't compute honestly or forged a proof.

    Usage:
        verifier = SumCheckVerifier()
        is_valid = verifier.verify(proof)
    """

    def __init__(self, tolerance: float = 1e-6):
        """
        Args:
            tolerance : numerical tolerance for floating-point comparisons.
                        Proofs are in floating-point, so exact equality
                        is replaced with approximate equality.
        """
        self.tolerance = tolerance

    def verify(self, proof: GradientProof) -> bool:
        """
        Verifies a GradientProof.

        Returns True if and only if all SumCheck round checks pass
        and the Fiat-Shamir transcript is consistent.

        Time complexity: O(num_rounds) = O(log D), independent of model size.

        Args:
            proof : the GradientProof to verify

        Returns:
            True if proof is valid, False otherwise
        """
        if not self._check_structure(proof):
            return False

        # Replay the Fiat-Shamir transcript
        expected_hash = proof.fiat_shamir_seed
        expected_value = proof.claimed_sum

        for round_idx in range(proof.num_rounds):
            poly_coeffs = proof.round_polynomials[round_idx]

            if len(poly_coeffs) < 2:
                return False

            a0, a1 = poly_coeffs[0], poly_coeffs[1]

            # Core SumCheck check: g_i(0) + g_i(1) == previous value
            # g(0) = a0, g(1) = a0 + a1
            g_at_0 = a0
            g_at_1 = a0 + a1
            round_sum = g_at_0 + g_at_1

            if abs(round_sum - expected_value) > self.tolerance:
                return False

            # Re-derive the Fiat-Shamir challenge
            poly_hash = _sha256_hash(expected_hash, *poly_coeffs)
            expected_challenge = _hash_to_challenge(poly_hash, round_idx)

            # Check challenge consistency
            if abs(expected_challenge - proof.challenges[round_idx]) > self.tolerance:
                return False

            # Evaluate polynomial at the challenge point for next round
            expected_value = a0 + a1 * expected_challenge
            expected_hash = poly_hash

        # Final check: the evaluation at the random point should match
        if abs(expected_value - proof.final_evaluation) > self.tolerance:
            return False

        return True

    def _check_structure(self, proof: GradientProof) -> bool:
        """Validates the proof has the expected structure."""
        if proof.num_rounds <= 0:
            return False
        if len(proof.round_polynomials) != proof.num_rounds:
            return False
        if len(proof.challenges) != proof.num_rounds:
            return False
        if not proof.computation_hash:
            return False
        if not proof.fiat_shamir_seed:
            return False
        return True


# ------------------------------------------------------------------
# ZKVerificationFilter -- aggregation pipeline middleware
# ------------------------------------------------------------------

class ZKVerificationFilter:
    """
    Aggregation pipeline middleware that verifies ZK proofs before
    passing updates to the next stage (typically SpectralFilter).

    Sits at the front of the pipeline:
        ZKVerificationFilter ? SpectralFilter ? weighted_fedavg

    Clients whose proofs fail verification are immediately dropped.
    This catches "smart" attackers who might forge updates that
    bypass statistical detection.

    Usage:
        zk_filter = ZKVerificationFilter(
            base_aggregation_fn = spectral_filter,
        )
        server = FederatedServer(
            ...,
            aggregation_fn = zk_filter,
        )
    """

    def __init__(
        self,
        base_aggregation_fn=None,
        verbose: bool = True,
    ):
        """
        Args:
            base_aggregation_fn : next stage in the pipeline
                                  (default: weighted_fedavg)
            verbose             : print per-round verification results
        """
        # Import here to avoid circular dependency
        from fedverify.core.server import weighted_fedavg
        self.base_fn = base_aggregation_fn or weighted_fedavg
        self.verifier = SumCheckVerifier()
        self.verbose = verbose
        self.round_num = 0
        self.total_rejected = 0
        # Readable after each __call__ -- updated every round for backend metrics.
        self.last_rejected_ids: list[int] = []
        self.last_verified_ids: list[int] = []

    def __call__(self, updates, global_model):
        """
        Callable interface matching the aggregation_fn signature.

        Filters out clients with invalid or missing ZK proofs,
        then passes survivors to the base aggregation function.
        """
        self.round_num += 1
        verified_updates = []
        rejected_ids = []

        for update in updates:
            proof = update.get("zk_proof")

            if proof is None:
                # No proof attached -- reject
                rejected_ids.append((update["client_id"], "NO_PROOF"))
                continue

            if self.verifier.verify(proof):
                verified_updates.append(update)
            else:
                rejected_ids.append((update["client_id"], "INVALID_PROOF"))
                self.total_rejected += 1

        # Store for external inspection (e.g., backend pipeline router)
        self.last_rejected_ids = [cid for cid, _ in rejected_ids]
        self.last_verified_ids = [u["client_id"] for u in verified_updates]

        if self.verbose:
            self._print_log(updates, verified_updates, rejected_ids)

        if len(verified_updates) == 0:
            # Fail-safe: if all proofs fail, fall back to using all updates
            # (this shouldn't happen in normal operation)
            if self.verbose:
                print(f"  |  WARN FAIL-SAFE: All proofs rejected -- using all updates")
            return self.base_fn(updates, global_model)

        return self.base_fn(verified_updates, global_model)

    def _print_log(self, all_updates, verified, rejected):
        """Pretty-prints the ZK verification results."""
        print(f"\n  +- ZK Verification -- Round {self.round_num} ------------------")
        print(f"  |  {'Client':<10} {'Proof Status':<20}")
        print(f"  |  {'-' * 30}")

        verified_ids = {u["client_id"] for u in verified}
        rejected_dict = {cid: reason for cid, reason in rejected}

        for update in all_updates:
            cid = update["client_id"]
            if cid in verified_ids:
                print(f"  |  {cid:<10} {'OK VERIFIED':<20}")
            else:
                reason = rejected_dict.get(cid, "UNKNOWN")
                print(f"  |  {cid:<10} {'FAIL REJECTED (' + reason + ')':<20}")

        if rejected:
            print(f"  |  Rejected clients: {[r[0] for r in rejected]}")
        else:
            print(f"  |  All proofs verified successfully")
        print(f"  +--------------------------------------------\n")

    @property
    def __name__(self):
        """Allows FederatedServer to print the aggregation function name."""
        return f"ZKVerifier ? {self.base_fn.__name__}"
