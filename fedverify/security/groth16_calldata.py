"""
fedverify/security/groth16_calldata.py

Converts a SnarkProof (from snark_prover.py) into the exact
(pA, pB, pC, pubSignals) calldata tuple the exported Solidity Groth16
verifier expects, via fedverify/security/circuits/groth16_calldata_bridge.js
-- see that file for why this shells out to snarkjs instead of re-deriving
the G2 coordinate-swap by hand.
"""

import json
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

from fedverify.security.snark_prover import SnarkProof

_BRIDGE_JS = Path(__file__).parent / "circuits" / "groth16_calldata_bridge.js"
_PROJECT_ROOT = Path(__file__).parents[2]


def proof_to_calldata(proof: SnarkProof) -> Tuple[List[int], List[List[int]], List[int], List[int]]:
    """Returns (pA, pB, pC, pubSignals) as plain Python ints, ready to pass
    to a web3.py contract function call matching
    verifyProof(uint[2], uint[2][2], uint[2], uint[N])."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        proof_path = tmp_dir / "proof.json"
        public_path = tmp_dir / "public.json"
        proof_path.write_text(json.dumps(proof.proof))
        public_path.write_text(json.dumps(proof.public_signals))

        result = subprocess.run(
            ["node", str(_BRIDGE_JS), str(proof_path), str(public_path)],
            capture_output=True, text=True, cwd=str(_PROJECT_ROOT),
        )
        if result.returncode != 0:
            raise RuntimeError(f"groth16_calldata_bridge.js failed:\n{result.stderr}")

        pA, pB, pC, pub = json.loads(result.stdout)
        to_int = lambda x: int(x, 16) if isinstance(x, str) else int(x)
        pA = [to_int(v) for v in pA]
        pB = [[to_int(v) for v in row] for row in pB]
        pC = [to_int(v) for v in pC]
        pub = [to_int(v) for v in pub]
        return pA, pB, pC, pub
