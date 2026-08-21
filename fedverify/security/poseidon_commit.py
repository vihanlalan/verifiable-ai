"""
fedverify/security/poseidon_commit.py

Python bridge to the Poseidon hash used inside the circom circuit
(fedverify/security/circuits/commit.circom, merkle.circom). Poseidon has no
mature, circomlib-compatible pure-Python implementation, so this shells out
to circomlibjs (Node) via fedverify/security/circuits/poseidon_bridge.js --
the same permutation/round-constants family the .circom templates compile
against, guaranteeing the commitments/roots computed here match what the
circuit recomputes from the private witness.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

_BRIDGE_JS = Path(__file__).parent / "circuits" / "poseidon_bridge.js"
_PROJECT_ROOT = Path(__file__).parents[2]  # contains node_modules/


def _run_bridge(command: str, payload: dict) -> dict:
    proc = subprocess.run(
        ["node", str(_BRIDGE_JS), command],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=str(_PROJECT_ROOT),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"poseidon_bridge.js {command} failed:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def commit_array(values: List[int]) -> int:
    """
    Sequential Poseidon(2) chain commitment over a list of field elements:
        acc_0 = 0
        acc_i = Poseidon(acc_{i-1}, values[i])
    Matches commit.circom's CommitArray template exactly.
    """
    values_str = [str(int(v)) for v in values]
    result = _run_bridge("commit", {"values": values_str})
    return int(result["commitment"])


def merkle_build(leaves: List[int]) -> Dict:
    """
    Builds a full binary Poseidon(2) Merkle tree over `leaves` (length must
    be a power of 2). Returns:
        {
            "root": int,
            "proofs": [ {"pathElements": [int,...], "pathIndices": [0/1,...]} , ... ]
        }
    Proof i corresponds to leaves[i], in the same order/convention as
    merkle.circom's MerkleProof template (pathIndices[d]=1 means the current
    node is the RIGHT child at level d).
    """
    leaves_str = [str(int(v)) for v in leaves]
    result = _run_bridge("merkle", {"leaves": leaves_str})
    return {
        "root": int(result["root"]),
        "proofs": [
            {
                "pathElements": [int(x) for x in p["pathElements"]],
                "pathIndices": [int(x) for x in p["pathIndices"]],
            }
            for p in result["proofs"]
        ],
    }
