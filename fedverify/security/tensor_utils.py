"""
fedverify/security/tensor_utils.py

Shared flatten/unflatten helpers for aggregators that operate on client
weight updates as flat vectors (SpectralFilter keeps its own copy of the
flatten half; the baseline aggregators in baseline_aggregators.py need
both directions, so they live here instead of being duplicated three times).
"""

from typing import Dict

import torch


def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Flattens a state dict into a single 1D float tensor, in dict order."""
    return torch.cat([v.cpu().float().flatten() for v in state_dict.values()])


def unflatten_like(flat: torch.Tensor, reference: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Reconstructs a state dict with the shapes/keys of `reference` from a
    flat 1D tensor produced by flatten_state_dict (same key order)."""
    out = {}
    offset = 0
    for key, ref_tensor in reference.items():
        numel = ref_tensor.numel()
        out[key] = flat[offset:offset + numel].view_as(ref_tensor).clone()
        offset += numel
    return out
