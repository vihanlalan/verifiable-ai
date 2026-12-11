"""
fedverify/security/witness_builder.py

Builds the circom witness input ("input.json") for one GradientStep proof:
quantizes a real-valued (weights, batch, lr) instance to fixed point, runs
the reference fixed-point SGD step (gradient_step_ref) to derive the
post-training weights, computes the Poseidon weight commitments and the
batch's Merkle root/proofs, and assembles everything into the field-element
JSON structure the compiled circuit (main.circom) expects.

Two entry points:
  build_honest_witness   -- claimed W1 is exactly what the reference
                             computation produces; a valid proof should exist.
  build_forged_witness   -- claimed W1 is an arbitrary attacker-supplied
                             weight delta (e.g. a scaled gradient); witness
                             generation is expected to fail because the
                             circuit independently recomputes the honest W1
                             internally and its `w1commit.out === w1Commit`
                             constraint will not be satisfiable.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from fedverify.security.circuit_params import BATCH, HID, IN, OUT
from fedverify.security.gradient_step_ref import Weights, gradient_step
from fedverify.security.poseidon_commit import commit_array, merkle_build
from fedverify.security.quantize import field_to_str_list, to_field


@dataclass
class GradientStepInstance:
    """Real-valued (unquantized) inputs to a proof, plus the resulting
    quantized artifacts needed to submit/verify the proof."""
    input_json: dict
    w0_commit: int
    w1_commit: int
    batch_root: int
    weights_before: Weights
    weights_after: Weights  # the reference-computed (honest) result


def demo_gradient_inputs(seed: int):
    """Create a reproducible synthetic training step for the API demos."""
    rng = np.random.default_rng(seed)
    L1W = rng.uniform(-1.0, 1.0, size=(IN, HID))
    L1B = rng.uniform(-0.5, 0.5, size=(HID,))
    L2W = rng.uniform(-1.0, 1.0, size=(HID, OUT))
    L2B = rng.uniform(-0.5, 0.5, size=(OUT,))
    x_batch = rng.uniform(-1.0, 1.0, size=(BATCH, IN))
    y_batch = rng.uniform(-1.0, 1.0, size=(BATCH, OUT))
    return L1W, L1B, L2W, L2B, x_batch, y_batch, 0.05


def _quantize_matrix(m: np.ndarray) -> List[List[int]]:
    return [[to_field(v) for v in row] for row in np.asarray(m, dtype=np.float64)]


def _quantize_vector(v: np.ndarray) -> List[int]:
    return [to_field(x) for x in np.asarray(v, dtype=np.float64).flatten()]


def _to_signed_int(field_elem: int, prime: int) -> int:
    """Un-reduces a field element back to a signed Python int (no /SCALE),
    for feeding into gradient_step_ref's pure-integer arithmetic."""
    field_elem = int(field_elem) % prime
    if field_elem > prime // 2:
        field_elem -= prime
    return field_elem


def _weights_to_signed_ints(w: Weights, prime: int) -> Weights:
    return Weights(
        L1W=[[_to_signed_int(v, prime) for v in row] for row in w.L1W],
        L1B=[_to_signed_int(v, prime) for v in w.L1B],
        L2W=[[_to_signed_int(v, prime) for v in row] for row in w.L2W],
        L2B=[_to_signed_int(v, prime) for v in w.L2B],
    )


def quantize_weights(L1W: np.ndarray, L1B: np.ndarray, L2W: np.ndarray, L2B: np.ndarray) -> Weights:
    from fedverify.security.circuit_params import FIELD_PRIME

    field_w = Weights(
        L1W=_quantize_matrix(L1W),
        L1B=_quantize_vector(L1B),
        L2W=_quantize_matrix(L2W),
        L2B=_quantize_vector(L2B),
    )
    # gradient_step_ref works on signed ints, not reduced field elements
    return _weights_to_signed_ints(field_w, FIELD_PRIME)


def _weights_field_flatten(w: Weights) -> List[int]:
    from fedverify.security.circuit_params import FIELD_PRIME

    return [v % FIELD_PRIME for v in w.flatten()]


def build_instance(
    L1W: np.ndarray,
    L1B: np.ndarray,
    L2W: np.ndarray,
    L2B: np.ndarray,
    x_batch: np.ndarray,   # BATCH x IN, real-valued
    y_batch: np.ndarray,   # BATCH x OUT, real-valued
    lr: float,
    forged_weights_after: Optional[Weights] = None,
) -> GradientStepInstance:
    """
    Builds a full GradientStepInstance. If `forged_weights_after` is given,
    it is used as the claimed W1 instead of the honestly-computed one
    (simulating a malicious client claiming an arbitrary weight delta).
    """
    from fedverify.security.circuit_params import FIELD_PRIME

    assert x_batch.shape == (BATCH, IN)
    assert y_batch.shape == (BATCH, OUT)

    w0 = quantize_weights(L1W, L1B, L2W, L2B)

    x_q = [[_to_signed_int(to_field(v), FIELD_PRIME) for v in row] for row in x_batch]
    y_q = [[_to_signed_int(to_field(v), FIELD_PRIME) for v in row] for row in y_batch]
    lr_q = _to_signed_int(to_field(lr), FIELD_PRIME)

    w1_honest = gradient_step(w0, x_q, y_q, lr_q)
    w1_claimed = forged_weights_after if forged_weights_after is not None else w1_honest

    w0_flat = _weights_field_flatten(w0)
    w1_flat = _weights_field_flatten(w1_claimed)

    w0_commit = commit_array(w0_flat)
    w1_commit = commit_array(w1_flat)

    # Merkle-commit the batch: leaf_b = CommitArray(x_b || y_b)
    leaves = []
    for b in range(BATCH):
        leaf_vals = [v % FIELD_PRIME for v in x_q[b]] + [v % FIELD_PRIME for v in y_q[b]]
        leaves.append(commit_array(leaf_vals))
    merkle = merkle_build(leaves)

    input_json = {
        "batchRoot": str(merkle["root"]),
        "w0Commit": str(w0_commit),
        "w1Commit": str(w1_commit),
        "lr": str(lr_q % FIELD_PRIME),
        "x": [field_to_str_list([v % FIELD_PRIME for v in row]) for row in x_q],
        "y": [field_to_str_list([v % FIELD_PRIME for v in row]) for row in y_q],
        "pathElements": [field_to_str_list(p["pathElements"]) for p in merkle["proofs"]],
        "pathIndices": [[str(i) for i in p["pathIndices"]] for p in merkle["proofs"]],
        "L1W": [field_to_str_list([v % FIELD_PRIME for v in row]) for row in w0.L1W],
        "L1B": field_to_str_list([v % FIELD_PRIME for v in w0.L1B]),
        "L2W": [field_to_str_list([v % FIELD_PRIME for v in row]) for row in w0.L2W],
        "L2B": field_to_str_list([v % FIELD_PRIME for v in w0.L2B]),
    }

    return GradientStepInstance(
        input_json=input_json,
        w0_commit=w0_commit,
        w1_commit=w1_commit,
        batch_root=merkle["root"],
        weights_before=w0,
        weights_after=w1_claimed,
    )
