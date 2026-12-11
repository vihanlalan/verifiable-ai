"""
fedverify/security/step_trace.py

Per-step Tier 1 verification -- makes Tensor-SumCheck's rank bound mean
something on real multi-step local training.

THE BUG THIS FIXES
------------------
Tier 1 used to prove ONE statement about a client's whole round:
    rank((W_before - W_after) / lr) <= num_samples * local_epochs
That bound is mathematically valid (the round's update is a sum of that many
rank-1 outer products) but vacuous: a 784x128 layer can never have rank
above 128, while a FEMNIST client's bound is ~3,350 x 2 = 6,700. No matrix,
honest or forged, could ever fail it. On top of that, SGD with momentum
mixes every earlier gradient into each step, so even a per-step weight
delta is not rank-bounded by the batch size.

WHAT IS PROVED NOW
------------------
The client records the gradient of EVERY mini-batch step (via a global
optimizer step pre-hook, so no model code changes) and submits that trace.
The verifier checks, for every step and every weight matrix:

  1. rank(grad_t) <= B, where B is the SERVER's configured batch size (not a
     client-chosen number). For a dense layer, grad = sum_b a_b * e_b^T over
     the batch, so an honest gradient always satisfies this. With B = 64
     against the 128-wide FEMNIST layers this is a real constraint: a
     made-up full-rank gradient (rank 128) is rejected.
  2. Replaying the declared optimizer (SGD w/ momentum, or Adam, with exact
     torch semantics) over the recorded gradients, starting from the global
     weights, reproduces the SUBMITTED weights. This binds the trace to the
     update -- a client cannot submit a clean trace and different weights.
  3. A hash-chain commitment over the whole trace matches, and Tensor-
     SumCheck proofs are valid for k steps chosen by Fiat-Shamir from that
     commitment (the prover cannot pick which steps get the full proof).

Layers whose own rank ceiling min(rows, cols) is <= B (e.g. the 10x128
output layer with B = 64) cannot violate the bound by construction; they
are still replay-checked, and are reported as `vacuous_layers` instead of
being silently counted as "verified".

WHAT IS STILL NOT PROVED (stated, not hidden)
---------------------------------------------
  - That the data was honest: a poisoned-but-real SGD step is a genuine
    rank-<=B gradient and passes. Tier 2 (DW-SVD) handles semantics.
  - That a forged gradient isn't itself rank <= B: an adversary can
    construct a rank-64 fake. The check stops arbitrary/full-rank edits,
    not adversarially low-rank ones.
  - Non-trainable buffers (BatchNorm running statistics) are not covered
    by gradients and are reported as `unverified_buffers`.
  - Not zero-knowledge: the verifier sees every step's gradient.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from fedverify.security.tensor_sumcheck import (
    TensorSumCheckProof,
    TensorSumCheckProver,
    TensorSumCheckVerifier,
)

# Measured noise floor: an honest float32 mini-batch gradient's singular
# values beyond the true rank sit at ~7e-8 of the largest one (784x128 and
# 128x128 layers, B = 64). 1e-5 leaves a >100x margin above that floor
# while any non-negligible extra direction still counts toward the rank.
RANK_RTOL = 1e-5

# Replay of float32 training in float64 differs only by accumulated
# rounding; measured honest error is far below this.
REPLAY_RTOL = 1e-3
REPLAY_ATOL = 1e-6

DEFAULT_SAMPLE_K = 4

SUPPORTED_OPTIMIZERS = ("SGD", "Adam")


class UnsupportedOptimizerError(RuntimeError):
    pass


# ----------------------------------------------------------------------
# Numerics
# ----------------------------------------------------------------------

def relative_rank(matrix: np.ndarray, rtol: float = RANK_RTOL) -> int:
    """Number of singular values above rtol * sigma_max. Scale-invariant,
    unlike an absolute cutoff (which miscounts float32 rounding noise as
    rank whenever sigma_max < 1)."""
    if matrix.size == 0:
        return 0
    s = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    if s[0] == 0.0:
        return 0
    return int(np.sum(s > rtol * s[0]))


# ----------------------------------------------------------------------
# Trace data structure
# ----------------------------------------------------------------------

@dataclass
class StepTrace:
    """Everything the verifier needs, and nothing chosen after the fact."""

    param_names: List[str]
    shapes: Dict[str, Tuple[int, ...]]
    optimizer: Dict                       # {"type", "lr", ...hyperparameters}
    batch_bound: int                      # rank bound used for every step
    grads: List[Dict[str, Optional[np.ndarray]]] = field(repr=False)
    commitment: str = ""
    sampled_steps: List[int] = field(default_factory=list)
    # (step, param_name) -> proof, for non-vacuous 2D params at sampled steps
    proofs: Dict[Tuple[int, str], TensorSumCheckProof] = field(default_factory=dict, repr=False)

    @property
    def num_steps(self) -> int:
        return len(self.grads)

    def nbytes(self) -> int:
        return sum(g.nbytes for step in self.grads for g in step.values() if g is not None)


def _meta_bytes(param_names, shapes, optimizer, batch_bound) -> bytes:
    meta = {
        "param_names": list(param_names),
        "shapes": {k: list(v) for k, v in shapes.items()},
        "optimizer": optimizer,
        "batch_bound": int(batch_bound),
    }
    return json.dumps(meta, sort_keys=True).encode()


def compute_commitment(param_names, shapes, optimizer, batch_bound, grads) -> str:
    """SHA-256 hash chain over the metadata and every step's gradients, in
    a fixed parameter order. Changing any value of any step changes it."""
    h = hashlib.sha256(_meta_bytes(param_names, shapes, optimizer, batch_bound)).digest()
    for t, step in enumerate(grads):
        sh = hashlib.sha256(h)
        sh.update(t.to_bytes(8, "little"))
        for name in param_names:
            g = step.get(name)
            sh.update(name.encode())
            if g is None:
                sh.update(b"\x00none")
            else:
                arr = np.ascontiguousarray(g, dtype="<f4")
                sh.update(str(arr.shape).encode())
                sh.update(arr.tobytes())
        h = sh.digest()
    return h.hex()


def sample_steps(commitment: str, num_steps: int, k: int) -> List[int]:
    """Fiat-Shamir step selection: derived from the commitment, so the
    client fixes the whole trace before learning which steps are proved."""
    if num_steps <= 0 or k <= 0:
        return []
    k = min(k, num_steps)
    chosen: List[int] = []
    counter = 0
    while len(chosen) < k:
        digest = hashlib.sha256(bytes.fromhex(commitment) + counter.to_bytes(8, "little")).digest()
        idx = int.from_bytes(digest, "big") % num_steps
        if idx not in chosen:
            chosen.append(idx)
        counter += 1
    return sorted(chosen)


def _is_vacuous(shape: Tuple[int, ...], batch_bound: int) -> bool:
    return len(shape) == 2 and min(shape) <= batch_bound


# ----------------------------------------------------------------------
# Recording (client side)
# ----------------------------------------------------------------------

def _optimizer_config(optimizer: torch.optim.Optimizer) -> Dict:
    kind = type(optimizer).__name__
    if kind not in SUPPORTED_OPTIMIZERS:
        raise UnsupportedOptimizerError(
            f"Per-step Tier 1 replay supports {SUPPORTED_OPTIMIZERS}, got {kind}"
        )
    if len(optimizer.param_groups) != 1:
        raise UnsupportedOptimizerError("Per-step Tier 1 replay needs a single param group")
    g = optimizer.param_groups[0]
    if g.get("maximize", False):
        raise UnsupportedOptimizerError("maximize=True is not supported")
    if kind == "SGD":
        return {
            "type": "SGD",
            "lr": float(g["lr"]),
            "momentum": float(g.get("momentum", 0.0)),
            "dampening": float(g.get("dampening", 0.0)),
            "nesterov": bool(g.get("nesterov", False)),
            "weight_decay": float(g.get("weight_decay", 0.0)),
        }
    if g.get("amsgrad", False):
        raise UnsupportedOptimizerError("Adam(amsgrad=True) is not supported")
    beta1, beta2 = g["betas"]
    return {
        "type": "Adam",
        "lr": float(g["lr"]),
        "beta1": float(beta1),
        "beta2": float(beta2),
        "eps": float(g["eps"]),
        "weight_decay": float(g.get("weight_decay", 0.0)),
    }


class TraceRecorder:
    """Context manager: while active, every optimizer.step() on `module`'s
    parameters records each parameter's gradient (just before the step).

        with TraceRecorder(model.model) as rec:
            model.train_round(loader, epochs, lr)
        trace = rec.finalize(batch_bound=loader.batch_size)
    """

    def __init__(self, module: torch.nn.Module):
        self.module = module
        self._named = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
        self._ids = {id(p) for _, p in self._named}
        self.grads: List[Dict[str, Optional[np.ndarray]]] = []
        self.optimizer_cfg: Optional[Dict] = None
        self._handle = None

    def _hook(self, optimizer, args, kwargs):
        params = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if not params & self._ids:
            return  # some other model's optimizer
        cfg = _optimizer_config(optimizer)
        if self.optimizer_cfg is None:
            self.optimizer_cfg = cfg
        elif cfg != self.optimizer_cfg:
            raise UnsupportedOptimizerError(
                "Optimizer hyperparameters changed mid-round; per-step replay needs them fixed"
            )
        step = {}
        for name, p in self._named:
            step[name] = None if p.grad is None else p.grad.detach().cpu().float().numpy().copy()
        self.grads.append(step)

    def __enter__(self):
        self._handle = register_optimizer_step_pre_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False

    def finalize(self, batch_bound: int, sample_k: int = DEFAULT_SAMPLE_K,
                 grads: Optional[List[Dict[str, Optional[np.ndarray]]]] = None) -> StepTrace:
        """Commits to the trace and proves the Fiat-Shamir-sampled steps.
        `grads` overrides the recorded gradients (used by the adversarial
        client in attackers.py to submit a rewritten trace)."""
        if self.optimizer_cfg is None:
            raise RuntimeError("No optimizer step was recorded")
        return build_trace(
            param_names=[n for n, _ in self._named],
            shapes={n: tuple(p.shape) for n, p in self._named},
            optimizer=self.optimizer_cfg,
            batch_bound=batch_bound,
            grads=self.grads if grads is None else grads,
            sample_k=sample_k,
        )


def build_trace(param_names, shapes, optimizer, batch_bound, grads, sample_k=DEFAULT_SAMPLE_K) -> StepTrace:
    if batch_bound is None or int(batch_bound) < 1:
        raise ValueError("batch_bound must be a positive integer (the loader's batch size)")
    batch_bound = int(batch_bound)
    commitment = compute_commitment(param_names, shapes, optimizer, batch_bound, grads)
    trace = StepTrace(
        param_names=list(param_names), shapes=dict(shapes), optimizer=dict(optimizer),
        batch_bound=batch_bound, grads=grads, commitment=commitment,
        sampled_steps=sample_steps(commitment, len(grads), sample_k),
    )
    trace.proofs = prove_trace_steps(trace, trace.sampled_steps)
    return trace


def prove_trace_steps(trace: StepTrace, steps) -> Dict[Tuple[int, str], TensorSumCheckProof]:
    """Produce the existing Tensor-SumCheck proofs for the requested steps."""
    prover = TensorSumCheckProver()
    proofs: Dict[Tuple[int, str], TensorSumCheckProof] = {}
    for t in steps:
        for name in trace.param_names:
            g = trace.grads[t].get(name)
            if g is None or g.ndim != 2 or _is_vacuous(g.shape, trace.batch_bound):
                continue
            g64 = g.astype(np.float64)
            # (W_before - W_after) / lr == g  with W_after = 0, lr = 1
            proofs[(t, name)] = prover.prove(g64, np.zeros_like(g64), lr=1.0, claimed_batch_size=trace.batch_bound)
    return proofs


# ----------------------------------------------------------------------
# Replay (exact torch.optim semantics, float64)
# ----------------------------------------------------------------------

def replay(optimizer: Dict, w0: Dict[str, np.ndarray], grads, param_names) -> Tuple[Dict[str, np.ndarray], Dict]:
    """Re-runs the declared optimizer over the recorded gradients.
    Returns (final_weights, optimizer_state). A parameter whose gradient is
    None at a step is skipped entirely at that step, exactly as torch does."""
    w = {n: np.asarray(w0[n], dtype=np.float64).copy() for n in param_names}
    kind = optimizer["type"]
    lr = optimizer["lr"]
    wd = optimizer.get("weight_decay", 0.0)

    if kind == "SGD":
        mu = optimizer["momentum"]
        damp = optimizer["dampening"]
        nesterov = optimizer["nesterov"]
        buf: Dict[str, Optional[np.ndarray]] = {n: None for n in param_names}
        for step in grads:
            for n in param_names:
                g = step.get(n)
                if g is None:
                    continue
                d = g.astype(np.float64)
                if wd:
                    d = d + wd * w[n]
                if mu:
                    if buf[n] is None:
                        buf[n] = d.copy()
                    else:
                        buf[n] = mu * buf[n] + (1.0 - damp) * d
                    d = d + mu * buf[n] if nesterov else buf[n]
                w[n] = w[n] - lr * d
        return w, {"momentum_buffer": buf}

    if kind == "Adam":
        b1, b2, eps = optimizer["beta1"], optimizer["beta2"], optimizer["eps"]
        m = {n: np.zeros_like(w[n]) for n in param_names}
        v = {n: np.zeros_like(w[n]) for n in param_names}
        t_count = {n: 0 for n in param_names}
        for step in grads:
            for n in param_names:
                g = step.get(n)
                if g is None:
                    continue
                d = g.astype(np.float64)
                if wd:
                    d = d + wd * w[n]
                t_count[n] += 1
                t = t_count[n]
                m[n] = b1 * m[n] + (1.0 - b1) * d
                v[n] = b2 * v[n] + (1.0 - b2) * d * d
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                denom = np.sqrt(v[n]) / np.sqrt(bc2) + eps
                w[n] = w[n] - (lr / bc1) * m[n] / denom
        return w, {"exp_avg": m, "exp_avg_sq": v, "step": t_count}

    raise UnsupportedOptimizerError(f"Unknown optimizer type {kind!r}")


# ----------------------------------------------------------------------
# Verification (server side)
# ----------------------------------------------------------------------

@dataclass
class TraceReport:
    ok: bool
    reason: str
    num_steps: int = 0
    batch_bound: int = 0
    max_rank_by_layer: Dict[str, int] = field(default_factory=dict)
    ceiling_by_layer: Dict[str, int] = field(default_factory=dict)
    vacuous_layers: List[str] = field(default_factory=list)
    replay_max_error: Optional[float] = None
    replay_tolerance: Optional[float] = None
    proofs_checked: int = 0
    rank_matrices_checked: int = 0
    unverified_buffers: List[str] = field(default_factory=list)
    failing_step: Optional[int] = None
    failing_layer: Optional[str] = None

    def to_dict(self) -> Dict:
        return dict(self.__dict__)


def _to_numpy(state: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    return {
        k: v.detach().cpu().double().numpy()
        for k, v in state.items()
        if isinstance(v, torch.Tensor) and v.is_floating_point()
    }


def verify_step_trace(
    trace: StepTrace,
    w_before: Dict[str, torch.Tensor],
    w_after: Dict[str, torch.Tensor],
    max_batch_size: int,
    expected_lr: Optional[float] = None,
    rank_rtol: float = RANK_RTOL,
    *,
    challenge_steps: Optional[Tuple[int, ...]] = None,
) -> TraceReport:
    """Runs all three Tier 1 checks. `max_batch_size` comes from the
    SERVER's configuration -- a client cannot loosen its own bound."""

    rank_checks = 0
    checked = 0

    def fail(reason, **kw):
        return TraceReport(ok=False, reason=reason, num_steps=trace.num_steps,
                           batch_bound=trace.batch_bound, rank_matrices_checked=rank_checks,
                           proofs_checked=checked, **kw)

    if max_batch_size is None or max_batch_size < 1:
        return fail("NO_SERVER_BATCH_BOUND")
    if not 1 <= trace.batch_bound <= max_batch_size:
        return fail("BATCH_BOUND_ABOVE_SERVER_LIMIT")
    if trace.optimizer.get("type") not in SUPPORTED_OPTIMIZERS:
        return fail("UNSUPPORTED_OPTIMIZER")
    if expected_lr is not None and not np.isclose(trace.optimizer.get("lr", -1.0), expected_lr, rtol=1e-9, atol=0.0):
        return fail("LR_MISMATCH")

    before = _to_numpy(w_before)
    after = _to_numpy(w_after)
    for n in trace.param_names:
        if n not in before or n not in after:
            return fail("PARAM_SET_MISMATCH", failing_layer=n)
        if tuple(before[n].shape) != tuple(trace.shapes[n]) or tuple(after[n].shape) != tuple(trace.shapes[n]):
            return fail("PARAM_SHAPE_MISMATCH", failing_layer=n)
    unverified = sorted(
        k for k in after
        if k not in trace.param_names and not np.array_equal(after[k], before.get(k, after[k]))
    )

    # The interactive mode validates every gradient before hashing or replay.
    # Canonical float32 matters because the commitment hashes float32 bytes.
    if challenge_steps is not None:
        if not challenge_steps or any(t < 0 or t >= trace.num_steps for t in challenge_steps):
            return fail("INVALID_CHALLENGE")
        if any(not np.all(np.isfinite(v)) for v in after.values()):
            return fail("NON_FINITE_UPDATE")
        for t, step in enumerate(trace.grads):
            if step.keys() != trace.shapes.keys():
                return fail("GRAD_PARAM_SET_MISMATCH", failing_step=t)
            for n, g in step.items():
                if g is None:
                    continue
                if g.dtype != np.float32 or tuple(g.shape) != tuple(trace.shapes[n]):
                    return fail("GRAD_FORMAT_MISMATCH", failing_step=t, failing_layer=n)
                if not np.all(np.isfinite(g)):
                    return fail("NON_FINITE_GRADIENT", failing_step=t, failing_layer=n)

    # 3a. Recompute the commitment and check the verifier's chosen steps.
    if compute_commitment(trace.param_names, trace.shapes, trace.optimizer, trace.batch_bound, trace.grads) != trace.commitment:
        return fail("COMMITMENT_MISMATCH")
    expected_steps = (list(challenge_steps) if challenge_steps is not None else
                      sample_steps(trace.commitment, trace.num_steps, len(trace.sampled_steps)))
    if expected_steps != trace.sampled_steps:
        return fail("SAMPLED_STEPS_MISMATCH")

    # 1. per-step rank bound, every step, every weight matrix
    matrices = [n for n in trace.param_names if len(trace.shapes[n]) == 2]
    ceiling = {n: int(min(trace.shapes[n])) for n in matrices}
    vacuous = [n for n in matrices if _is_vacuous(trace.shapes[n], trace.batch_bound)]
    max_rank = {n: 0 for n in matrices}
    # Every step, always: sampling the rank scan would let a single
    # full-rank step (the forgery's residual) through with probability
    # 1 - k/T. Sampling only applies to the Tensor-SumCheck proofs.
    for t in range(trace.num_steps):
        step = trace.grads[t]
        for n in matrices:
            g = step.get(n)
            if g is None:
                continue
            if tuple(g.shape) != tuple(trace.shapes[n]):
                return fail("GRAD_SHAPE_MISMATCH", failing_step=t, failing_layer=n)
            if challenge_steps is None and not np.all(np.isfinite(g)):
                return fail("NON_FINITE_GRADIENT", failing_step=t, failing_layer=n)
            r = relative_rank(g, rank_rtol)
            rank_checks += 1
            max_rank[n] = max(max_rank[n], r)
            if r > trace.batch_bound:
                return fail("STEP_RANK_EXCEEDS_BATCH", failing_step=t, failing_layer=n,
                            max_rank_by_layer=max_rank, ceiling_by_layer=ceiling, vacuous_layers=vacuous)

    # 2. replay reproduces the submitted weights
    replayed, _ = replay(trace.optimizer, before, trace.grads, trace.param_names)
    worst, worst_tol, worst_layer = 0.0, 0.0, None
    for n in trace.param_names:
        delta_scale = float(np.max(np.abs(after[n] - before[n]))) if after[n].size else 0.0
        tol = REPLAY_ATOL + REPLAY_RTOL * delta_scale
        err = float(np.max(np.abs(replayed[n] - after[n]))) if after[n].size else 0.0
        if challenge_steps is not None and not np.isfinite(err):
            return fail("NON_FINITE_REPLAY", failing_layer=n)
        if err / tol > (worst / worst_tol if worst_tol else 0.0):
            worst, worst_tol, worst_layer = err, tol, n
        if err > tol:
            return fail("REPLAY_MISMATCH", failing_layer=n, replay_max_error=err, replay_tolerance=tol,
                        max_rank_by_layer=max_rank, ceiling_by_layer=ceiling, vacuous_layers=vacuous)

    # 3b. Tensor-SumCheck proofs at the sampled steps
    verifier = TensorSumCheckVerifier(rank_rtol=rank_rtol)
    for t in trace.sampled_steps:
        for n in matrices:
            g = trace.grads[t].get(n)
            if g is None or n in vacuous:
                continue
            proof = trace.proofs.get((t, n))
            if proof is None:
                return fail("MISSING_SAMPLED_PROOF", failing_step=t, failing_layer=n)
            if proof.claimed_batch_size != trace.batch_bound:
                return fail("PROOF_BOUND_MISMATCH", failing_step=t, failing_layer=n)
            g64 = g.astype(np.float64)
            if not verifier.verify(proof, g64, np.zeros_like(g64), 1.0):
                return fail("SAMPLED_PROOF_INVALID", failing_step=t, failing_layer=n)
            checked += 1

    return TraceReport(
        ok=True, reason="OK", num_steps=trace.num_steps, batch_bound=trace.batch_bound,
        max_rank_by_layer=max_rank, ceiling_by_layer=ceiling, vacuous_layers=vacuous,
        replay_max_error=worst, replay_tolerance=worst_tol, proofs_checked=checked,
        rank_matrices_checked=rank_checks, unverified_buffers=unverified,
    )


# ----------------------------------------------------------------------
# Adversarial helper: rewrite a trace so it replays to arbitrary weights
# ----------------------------------------------------------------------

def forge_trace_for_target(
    optimizer: Dict,
    param_names: List[str],
    w0: Dict[str, np.ndarray],
    honest_grads: List[Dict[str, Optional[np.ndarray]]],
    target: Dict[str, np.ndarray],
    scale: float = 1.0,
) -> List[Dict[str, Optional[np.ndarray]]]:
    """The strongest consistent-trace strategy for an update-editing attacker
    (scaling + post-hoc layer edits): multiply every gradient by `scale`
    (replay is linear in the gradients for SGD without weight decay), then
    append ONE extra step that carries the remaining residual, touching only
    the parameters that still differ. The extra step passes the rank check
    exactly when the residual itself is rank <= B -- i.e. this attacker is
    caught iff its edit is a high-rank change to a non-vacuous layer."""
    if optimizer["type"] != "SGD" or optimizer.get("weight_decay", 0.0) or optimizer.get("nesterov", False):
        raise UnsupportedOptimizerError("trace forging is implemented for plain SGD(+momentum) only")

    grads = [
        {n: (None if g is None else (g.astype(np.float64) * scale).astype(np.float32)) for n, g in step.items()}
        for step in honest_grads
    ]
    replayed, state = replay(optimizer, w0, grads, param_names)
    buf = state["momentum_buffer"]
    lr, mu, damp = optimizer["lr"], optimizer["momentum"], optimizer["dampening"]

    extra: Dict[str, Optional[np.ndarray]] = {n: None for n in param_names}
    touched = False
    for n in param_names:
        target_n = np.asarray(target[n], dtype=np.float64)
        residual = target_n - replayed[n]
        # Only carry residuals the verifier would actually see (same
        # tolerance as verify_step_trace). Sub-tolerance float32 rounding
        # leftovers must NOT become an extra step: relative rank is
        # scale-invariant, so pure rounding noise would count as full rank.
        delta_scale = float(np.max(np.abs(target_n - np.asarray(w0[n], dtype=np.float64)))) if target_n.size else 0.0
        if float(np.max(np.abs(residual), initial=0.0)) <= 0.5 * (REPLAY_ATOL + REPLAY_RTOL * delta_scale):
            continue
        # want: w_new = w - lr * d_eff = target  =>  d_eff = -residual / lr
        d_eff = -residual / lr
        if mu and buf[n] is not None:
            g = (d_eff - mu * buf[n]) / (1.0 - damp)
        else:
            g = d_eff
        extra[n] = g.astype(np.float32)
        touched = True
    if touched:
        grads.append(extra)
    return grads
