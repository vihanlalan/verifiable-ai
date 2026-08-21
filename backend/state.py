"""Process-wide state shared across routers: the most recently generated
SNARK proof (so the on-chain router can submit it without regenerating),
and the singleton on-chain bridge / deployment.
"""

from typing import Any, Dict, Optional

state: Dict[str, Any] = {
    "last_snark_proof": None,       # SnarkProof
    "last_public_signals": None,
    "bridge": None,                 # OnChainBridge
    "judge_address": None,
    "verifier_address": None,
    "registered_clients": [],
}
