"""
fedverify/contracts/parameter_merkle.py

Parameter-Granular Merkle Tree (BMLP extension, FedVerify 2.0 blueprint
Sec. IV.4) -- lets anyone challenge a SINGLE weight value inside a
committed layer, rather than only the whole-tensor leaves that
blockchain_bridge.compute_merkle_root uses for the top-level BMLP commit.

Standard Merkle-proof architecture: the full tree only ever exists
off-chain (it would be absurd to store per-parameter data on-chain); what's
committed on-chain is just the root, and a proof is EXTRACTED off-chain
(get_parameter_proof) and VERIFIED on-chain (Verifier.sol's
verifyParameterProof, or verify_parameter_proof here for the off-chain
mirror used by tests). This is the getParameterProof(layer, index)
capability the blueprint asks for -- "getParameterProof" is the extraction
half; the contract-side half is a verify function, since a Merkle root
can't be un-hashed on demand.

Leaf encoding: leaf_i = keccak256(uint256(i) || fixed_point(value_i)),
using the same fixed-point quantization (quantize.to_field, without the
BN128 field reduction -- just the SCALE multiply) as the rest of this
repo, so a value tampered with even slightly changes its leaf. Internal
nodes use ORDERED (not sorted-pair) keccak256(left || right), keeping
positional information so a path can be replayed purely from
`index`'s bits -- unlike Verifier.sol's existing sorted-pair
verifyProof(), which deliberately discards position because it only needs
one-of-N set membership, not a specific index.
"""

from dataclasses import dataclass
from typing import Dict, List

import torch
from eth_utils import keccak

from fedverify.security.circuit_params import SCALE


def _leaf(index: int, value: float) -> bytes:
    scaled = round(value * SCALE)
    return keccak(index.to_bytes(32, "big", signed=False) + (scaled & ((1 << 256) - 1)).to_bytes(32, "big"))


def _hash_pair(left: bytes, right: bytes) -> bytes:
    return keccak(left + right)


@dataclass
class LayerMerkleTree:
    layer_name: str
    shape: tuple
    root: bytes
    levels: List[List[bytes]]  # levels[0] = leaves, levels[-1] = [root]


def build_layer_merkle_tree(layer_name: str, tensor: torch.Tensor) -> LayerMerkleTree:
    """Builds a positional Merkle tree over every individual weight in
    `tensor` (flattened, row-major), padding with zero-leaves up to the
    next power of two so every real index has a well-defined sibling path."""
    flat = tensor.detach().cpu().float().flatten().tolist()
    n = len(flat)
    size = 1
    while size < max(n, 1):
        size *= 2

    leaves = [_leaf(i, flat[i] if i < n else 0.0) for i in range(size)]
    levels = [leaves]
    cur = leaves
    while len(cur) > 1:
        nxt = [_hash_pair(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
        levels.append(nxt)
        cur = nxt

    return LayerMerkleTree(layer_name=layer_name, shape=tuple(tensor.shape), root=cur[0], levels=levels)


def compute_layer_merkle_roots(state_dict: Dict[str, torch.Tensor]) -> Dict[str, bytes]:
    """One parameter-granular Merkle root per named tensor in the state
    dict -- the per-layer commitments that back getParameterProof."""
    return {name: build_layer_merkle_tree(name, tensor).root for name, tensor in state_dict.items()}


def get_parameter_proof(tree: LayerMerkleTree, index: int) -> Dict:
    """Extracts the sibling path proving `tree`'s leaf at `index` is part
    of `tree.root` -- the getParameterProof(layer, index) capability."""
    if not (0 <= index < len(tree.levels[0])):
        raise IndexError(f"index {index} out of range for layer of size {len(tree.levels[0])}")

    path = []
    path_indices = []  # 0 = current node is the LEFT child, 1 = RIGHT child
    idx = index
    for level in tree.levels[:-1]:
        sibling_idx = idx ^ 1
        path.append(level[sibling_idx])
        path_indices.append(idx & 1)
        idx //= 2

    return {
        "layer": tree.layer_name,
        "index": index,
        "leaf": tree.levels[0][index],
        "path": path,
        "path_indices": path_indices,
        "root": tree.root,
    }


def verify_parameter_proof(root: bytes, leaf: bytes, path: List[bytes], path_indices: List[int]) -> bool:
    """Off-chain mirror of Verifier.sol's verifyParameterProof -- used to
    unit-test the proof-extraction logic before ever touching the EVM."""
    node = leaf
    for sibling, is_right in zip(path, path_indices):
        node = _hash_pair(sibling, node) if is_right else _hash_pair(node, sibling)
    return node == root
