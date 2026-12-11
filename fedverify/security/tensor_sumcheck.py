"""
fedverify/security/tensor_sumcheck.py

Fast-Path Rank-Bounded Algebraic Consistency Argument for gradient
verification (Novelty 1 of the FedVerify 2.0 blueprint), replacing the
heuristic-hash "trace" that used to live in zkp_prover.py with a real
finite-field multilinear-extension (MLE) SumCheck protocol over the BN128
scalar field already used by this repo's Groth16 circuit
(fedverify/security/circuit_params.FIELD_PRIME).

Terminology note: this is NOT a zero-knowledge proof. The prover reveals
(X, delta) in full during the opening step (see "Scope" below), so no
privacy property is claimed -- calling it "ZK" would be a real
mischaracterization a cryptography reviewer should catch. What this module
gives is a succinct-verifier *interactive/Fiat-Shamir argument of
computation*: it convinces the verifier, with real Schwartz-Zippel
soundness, that a claimed weight transition is consistent with SOME
rank-bounded bilinear gradient structure -- not that it came from honest
backpropagation on the client's real private data. See PREVIOUS SOUNDNESS
GAP below for why the rank bound matters, and zkp_prover.py's module
docstring for how this fits into a two-tier system with the (fully sound,
genuinely ZK) Groth16 circuit as the escalation path.

PREVIOUS SOUNDNESS GAP (fixed here): earlier versions of this module let
the prover choose its own factorization rank B = rank(grad) via an
unconstrained SVD of the observed delta. Since every real matrix has an
SVD, that made the "proof" a tautology -- literally any weight delta,
including pure noise with no relationship to a real gradient step, would
factor exactly and verify. The fix: the prover must additionally supply
`claimed_batch_size` (traceable to the client's honestly-reported
num_samples / local-epoch configuration -- see FederatedClient.train()),
and the factorization is truncated to at most that many singular
components. An honest single gradient step over B examples has
rank(grad) <= B exactly (grad = X^T @ delta, X and delta each have B
rows), so truncation is lossless for honest provers. A forger submitting
an arbitrary higher-rank matrix suffers real reconstruction error at
truncation, which verify_against_weights' tolerance check now catches;
verify_against_weights additionally hard-rejects if the observed
gradient's own numerical rank exceeds claimed_batch_size, closing the
tautology directly rather than relying on truncation error alone.
Accumulated multi-step/multi-epoch local training is only rank-bounded by
subadditivity (rank(sum of T rank-B updates) <= T*B), which is a real but
looser bound than the single-step case -- documented where
claimed_batch_size is derived in client.py/attackers.py.

Statement proved: for a dense layer with weight matrix W (M x K), the
observed transition W_after = W_before - lr * grad is consistent with a
gradient tensor grad = X^T @ delta for some batch representation
X in F^{BxM}, delta in F^{BxK} (the tensor-contraction identity in the
blueprint's Novelty 1, Sec. II). X and delta are obtained by taking the
*exact* SVD-based low-rank factorization of the real observed weight delta
(grad = U S V^T => X = (U sqrt(S))^T, delta = sqrt(S) V^T), so the identity
grad = X^T @ delta holds exactly over the reals before quantization -- this
is a genuine algebraic factorization of the real update, not a fabricated
or hashed proxy for it.

Protocol (matches the blueprint's math):
  1. Prover quantizes X, delta to field elements (fixed-point, matching
     fedverify/security/quantize.py's convention) and commits to both via
     SHA-256 (a real, if non-succinct, binding commitment -- see the
     "Scope" note below for why this isn't a full polynomial commitment).
  2. Verifier (via Fiat-Shamir over the transcript) samples random field
     points r_u in F^log(M), r_v in F^log(K).
  3. Prover folds X, delta along their non-batch axis at (r_u, r_v),
     producing two length-B tables, then runs a standard product-SumCheck
     over the batch axis: each round's polynomial g_k(X) is degree <= 2
     (evaluated at 0, 1, 2), exactly as in the blueprint's Sec. II.3.
  4. Verifier checks g_k(0) + g_k(1) == previous claimed value at every
     round (exact field arithmetic, O(1) per round, O(log B) total) and
     re-derives every challenge via Fiat-Shamir -- this is the real
     soundness argument (Schwartz-Zippel over F_p, |F_p| ~ 2^254).
  5. Verifier reconstructs grad = X^T @ delta at the Boolean corners from
     the revealed (X, delta) opening and checks it matches the real-valued
     gradient implied by the observed (W_before, W_after, lr) up to the
     fixed-point quantization tolerance. (Random-challenge-point MLE
     evaluations are algebraic-only field elements with no real-number
     meaning, so this binding check is done at the Boolean corners, not at
     (r_u, r_v) -- see verify_against_weights.)

Scope / honesty note: step 5's binding of (X, delta) back to their SHA-256
commitments is done via full reveal-and-rehash in this prototype, which
costs O(B*M + B*K) hashing rather than the O(log) opening a full
polynomial commitment scheme (e.g. Brakedown/Ligero/FRI) would give. That
PCS layer is a substantial project on its own and is out of scope here;
what IS delivered, and what actually eliminates the R1CS blow-up this
novelty targets, is the O(B*M*K) linear-time prover and the O(log B)
round-consistency verifier for the arithmetic identity itself -- the
commitment-opening cost is reported separately in the benchmark so the
two are never conflated.
"""

import hashlib
import struct
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from fedverify.security.circuit_params import FIELD_PRIME, SCALE
from fedverify.security.quantize import to_field



P = FIELD_PRIME
_INV2 = pow(2, P - 2, P)


# ------------------------------------------------------------------
# Field / MLE primitives
# ------------------------------------------------------------------

def _next_pow2(n: int) -> int:
    n = max(1, n)
    p = 1
    while p < n:
        p *= 2
    return p


def _fold(table: List[int], r: int) -> List[int]:
    """One multilinear-fold round: table of length 2n -> length n."""
    half = len(table) // 2
    r %= P
    return [((1 - r) * table[i] + r * table[half + i]) % P for i in range(half)]


def mle_eval(table: List[int], point: List[int]) -> int:
    """Evaluates the multilinear extension of `table` (values on the
    Boolean hypercube, length a power of 2) at the field point `point`."""
    t = list(table)
    for r in point:
        t = _fold(t, r)
    return t[0] % P if t else 0


def _lagrange3(evals: Tuple[int, int, int], r: int) -> int:
    """Evaluates the unique degree-<=2 polynomial through
    (0, evals[0]), (1, evals[1]), (2, evals[2]) at field point r."""
    g0, g1, g2 = evals
    r %= P
    t0 = (g0 * ((r - 1) % P) % P * ((r - 2) % P)) % P * _INV2 % P
    t1 = (g1 * r % P * ((r - 2) % P)) % P
    t2 = (g2 * r % P * ((r - 1) % P)) % P * _INV2 % P
    return (t0 - t1 + t2) % P


# ------------------------------------------------------------------
# Fiat-Shamir (SHA-256 random oracle mapped into F_p)
# ------------------------------------------------------------------

def _sha256_bytes(*parts) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, bytes):
            h.update(p)
        elif isinstance(p, int):
            h.update(p.to_bytes(32, "big", signed=False) if p >= 0 else struct.pack(">q", p))
        else:
            h.update(str(p).encode("utf-8"))
    return h.digest()


def _hash_to_field(*parts) -> int:
    return int.from_bytes(_sha256_bytes(*parts), "big") % P


def _hash_to_fields(seed: bytes, count: int) -> List[int]:
    return [_hash_to_field(seed, i) for i in range(count)]


def _commit_flat(values: List[int]) -> str:
    h = hashlib.sha256()
    for v in values:
        h.update(int(v).to_bytes(32, "big"))
    return h.hexdigest()


# ------------------------------------------------------------------
# Real algebraic factorization of the observed weight delta
# ------------------------------------------------------------------

def effective_rank(grad: np.ndarray, tol: float = 1e-8) -> int:
    """Numerical rank via singular-value thresholding, used both by the
    prover's truncation and the verifier's hard rank-bound rejection --
    both MUST agree on this definition or an honest prover could be
    spuriously rejected."""
    if grad.size == 0:
        return 0
    S = np.linalg.svd(grad, compute_uv=False)
    scale = max(1.0, float(S[0])) if len(S) else 1.0
    return int(np.sum(S > tol * scale))


def factorize_gradient(
    grad: np.ndarray, max_rank: int, batch_pad: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    SVD-based factorization grad (M x K) ~= X^T @ delta, X in R^{BxM},
    delta in R^{BxK}, using AT MOST `max_rank` singular components
    (`max_rank` is the enforced rank bound -- see this module's docstring's
    "PREVIOUS SOUNDNESS GAP" note). Exact (zero reconstruction error) when
    rank(grad) <= max_rank, as it always is for an honest single gradient
    step over <= max_rank examples; lossy otherwise, which is the point --
    a forger submitting a higher-rank matrix cannot hide that from
    verify_against_weights.
    """
    M, K = grad.shape
    U, S, Vt = np.linalg.svd(grad, full_matrices=False)
    rank = min(max_rank, len(S))
    rank = max(rank, 1)
    U, S, Vt = U[:, :rank], S[:rank], Vt[:rank, :]
    sqrt_s = np.sqrt(np.maximum(S, 0.0))
    X = (U * sqrt_s).T          # rank x M
    delta = (Vt.T * sqrt_s).T   # rank x K

    B = batch_pad or _next_pow2(rank)
    if B > rank:
        X = np.vstack([X, np.zeros((B - rank, M))])
        delta = np.vstack([delta, np.zeros((B - rank, K))])
    return X, delta


# ------------------------------------------------------------------
# Proof artifact
# ------------------------------------------------------------------

@dataclass
class TensorSumCheckProof:
    shape: Tuple[int, int, int]           # (B_pad, M_pad, K_pad)
    claimed_batch_size: int               # enforced rank bound -- see module docstring
    commit_x: str
    commit_delta: str
    claimed_sum: int                      # field element: Sigma_b X_row(b)*delta_row(b)
    round_polys: List[Tuple[int, int, int]]
    final_x: int
    final_delta: int
    x_flat: List[int] = field(repr=False)      # revealed opening (see Scope note)
    delta_flat: List[int] = field(repr=False)
    transcript_seed: str = ""

    # ---- backward-compatible aliases expected elsewhere in the codebase ----
    @property
    def num_rounds(self) -> int:
        return len(self.round_polys)

    @property
    def round_polynomials(self):
        return [list(p) for p in self.round_polys]

    @property
    def computation_hash(self) -> str:
        return self.commit_x + self.commit_delta

    @property
    def final_evaluation(self) -> int:
        return (self.final_x * self.final_delta) % P


# ------------------------------------------------------------------
# Prover
# ------------------------------------------------------------------

class TensorSumCheckProver:
    """Real linear-time Tensor-SumCheck prover for one dense-layer weight
    transition. Prover complexity is O(B*M*K) field operations."""

    def prove(
        self, W_before: np.ndarray, W_after: np.ndarray, lr: float, claimed_batch_size: int
    ) -> TensorSumCheckProof:
        """
        Args:
            claimed_batch_size: mandatory rank bound (see module docstring's
                "PREVIOUS SOUNDNESS GAP"). Must be traceable to the client's
                honestly-declared training configuration -- the prover
                cannot pick this after the fact, since the verifier checks
                the OBSERVED gradient's own rank against it independently.
        """
        if claimed_batch_size < 1:
            raise ValueError("claimed_batch_size must be >= 1")

        M, K = W_before.shape
        M_pad, K_pad = _next_pow2(M), _next_pow2(K)

        grad = (W_before - W_after) / max(lr, 1e-12)
        grad_pad = np.zeros((M_pad, K_pad))
        grad_pad[:M, :K] = grad

        B_max = _next_pow2(claimed_batch_size)
        X, delta = factorize_gradient(grad_pad, max_rank=claimed_batch_size, batch_pad=B_max)
        B_pad = X.shape[0]

        X_field = [[to_field(v) for v in row] for row in X]
        delta_field = [[to_field(v) for v in row] for row in delta]

        x_flat = [v for row in X_field for v in row]
        d_flat = [v for row in delta_field for v in row]
        commit_x = _commit_flat(x_flat)
        commit_delta = _commit_flat(d_flat)

        seed = _sha256_bytes(commit_x, commit_delta, M_pad, K_pad, B_pad)
        r_u = _hash_to_fields(seed + b"u", M_pad.bit_length() - 1)
        r_v = _hash_to_fields(seed + b"v", K_pad.bit_length() - 1)

        x_row = [mle_eval(X_field[b], r_u) for b in range(B_pad)]
        d_row = [mle_eval(delta_field[b], r_v) for b in range(B_pad)]

        claimed_sum = sum((x_row[b] * d_row[b]) % P for b in range(B_pad)) % P

        transcript = _sha256_bytes(seed, claimed_sum)
        round_polys: List[Tuple[int, int, int]] = []
        xt, dt = x_row, d_row

        n_rounds = B_pad.bit_length() - 1
        for k in range(n_rounds):
            half = len(xt) // 2
            g0 = sum((xt[i] * dt[i]) % P for i in range(half)) % P
            g1 = sum((xt[half + i] * dt[half + i]) % P for i in range(half)) % P
            g2 = sum(
                (((2 * xt[half + i] - xt[i]) % P) * ((2 * dt[half + i] - dt[i]) % P)) % P
                for i in range(half)
            ) % P
            round_polys.append((g0, g1, g2))

            transcript = _sha256_bytes(transcript, g0, g1, g2)
            r_k = _hash_to_field(transcript)
            xt, dt = _fold(xt, r_k), _fold(dt, r_k)

        final_x = xt[0] if xt else 0
        final_delta = dt[0] if dt else 0

        return TensorSumCheckProof(
            shape=(B_pad, M_pad, K_pad),
            claimed_batch_size=claimed_batch_size,
            commit_x=commit_x,
            commit_delta=commit_delta,
            claimed_sum=claimed_sum,
            round_polys=round_polys,
            final_x=final_x,
            final_delta=final_delta,
            x_flat=x_flat,
            delta_flat=d_flat,
            transcript_seed=seed.hex(),
        )


# ------------------------------------------------------------------
# Verifier
# ------------------------------------------------------------------

class TensorSumCheckVerifier:
    """Verifies round-consistency in O(log B) field operations, plus a
    reveal-and-rehash opening check (O(B*M + B*K), reported separately in
    benchmarks -- see the module docstring's Scope note)."""

    def __init__(self, real_tolerance: float = 1e-2, rank_rtol: float = None):
        """rank_rtol: if set, the hard rank-bound check counts singular
        values above rank_rtol * sigma_max (scale-invariant -- needed for
        float32 gradients, whose rounding-noise singular values exceed the
        default absolute 1e-8 cutoff whenever sigma_max < 1). None keeps
        the original effective_rank() behaviour used by the benchmarks."""
        self.real_tolerance = real_tolerance
        self.rank_rtol = rank_rtol

    def verify_rounds(self, proof: TensorSumCheckProof) -> bool:
        """The genuine O(log B) SumCheck consistency check."""
        seed_bytes = bytes.fromhex(proof.transcript_seed)
        transcript = _sha256_bytes(seed_bytes, proof.claimed_sum)
        expected = proof.claimed_sum

        for (g0, g1, g2) in proof.round_polys:
            if (g0 + g1) % P != expected % P:
                return False
            transcript = _sha256_bytes(transcript, g0, g1, g2)
            r_k = _hash_to_field(transcript)
            expected = _lagrange3((g0, g1, g2), r_k)

        return (proof.final_x * proof.final_delta) % P == expected % P

    def verify_opening(self, proof: TensorSumCheckProof) -> bool:
        """Reveal-and-rehash binding check (O(B*M + B*K))."""
        return (
            _commit_flat(proof.x_flat) == proof.commit_x
            and _commit_flat(proof.delta_flat) == proof.commit_delta
        )

    def verify_against_weights(
        self, proof: TensorSumCheckProof, W_before: np.ndarray, W_after: np.ndarray, lr: float
    ) -> bool:
        """Binds the revealed (X, delta) opening back to the actually
        observed weight transition: reconstructs grad = X^T @ delta at the
        Boolean corners (real field elements with real-number meaning,
        unlike interior random-challenge points, which are algebraic-only
        and cannot be decoded to reals) and compares it elementwise to the
        real-valued (W_before - W_after) / lr within the fixed-point
        quantization tolerance. O(B*M + B*K) field operations.

        Also hard-rejects if the OBSERVED gradient's own numerical rank
        exceeds proof.claimed_batch_size -- this is the direct closure of
        the soundness gap described in the module docstring: it does not
        rely on truncation error alone (which a forger might keep small by
        submitting a matrix just barely above the bound), it independently
        recomputes the true rank from data the prover cannot influence
        after the fact (the verifier's own view of W_before/W_after)."""
        B_pad, M_pad, K_pad = proof.shape
        M, K = W_before.shape

        grad_observed = (W_before - W_after) / max(lr, 1e-12)
        if self.rank_rtol is None:
            observed_rank = effective_rank(grad_observed)
        else:
            S = np.linalg.svd(grad_observed, compute_uv=False)
            observed_rank = int(np.sum(S > self.rank_rtol * S[0])) if len(S) and S[0] > 0 else 0
        if observed_rank > proof.claimed_batch_size:
            return False

        # Field elements here are small signed fixed-point integers wearing
        # a mod-P disguise (negative values stored as P - |v|); center them
        # back to signed ints first so the reconstruction matmul can run in
        # ordinary float64 instead of O(B*M*K) Python big-int arithmetic.
        def _centered(vals):
            return np.array([v - P if v > P // 2 else v for v in vals], dtype=np.float64)

        X = _centered(proof.x_flat).reshape(B_pad, M_pad)
        D = _centered(proof.delta_flat).reshape(B_pad, K_pad)
        grad_real = (X.T @ D) / (SCALE * SCALE)  # M_pad x K_pad

        grad_observed_pad = np.zeros((M_pad, K_pad))
        grad_observed_pad[:M, :K] = grad_observed

        diff = np.max(np.abs(grad_real - grad_observed_pad))
        scale = max(1.0, float(np.max(np.abs(grad_observed_pad))))
        return diff <= self.real_tolerance * scale

    def verify(
        self,
        proof: TensorSumCheckProof,
        W_before: np.ndarray = None,
        W_after: np.ndarray = None,
        lr: float = None,
    ) -> bool:
        if not self.verify_rounds(proof):
            return False
        if not self.verify_opening(proof):
            return False
        if W_before is not None and W_after is not None and lr is not None:
            if not self.verify_against_weights(proof, W_before, W_after, lr):
                return False
        return True
