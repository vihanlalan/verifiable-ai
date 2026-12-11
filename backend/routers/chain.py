"""Live on-chain deployment/interaction, driving the real
fedverify/contracts/onchain_bridge.py against an in-process py-evm test
chain -- real transactions, real gas accounting, not a mock.
"""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fedverify.contracts.onchain_bridge import OnChainBridge
from fedverify.security.groth16_calldata import proof_to_calldata
from fedverify.security.snark_prover import SnarkProver
from fedverify.security.witness_builder import build_instance, demo_gradient_inputs

from backend.state import state

router = APIRouter(prefix="/api/chain", tags=["chain"])


def _bridge() -> OnChainBridge:
    if state["bridge"] is None:
        raise HTTPException(400, "Chain not deployed yet -- call POST /api/chain/deploy first")
    return state["bridge"]


def _deploy_local_demo(bridge: OnChainBridge, prover: SnarkProver | None = None):
    if prover is None or not prover.zkey_path.is_file():
        return bridge.deploy()
    with TemporaryDirectory() as directory:
        verifier = Path(directory) / "Groth16Verifier.sol"
        prover.export_solidity_verifier(verifier)
        return bridge.deploy(verifier_source=verifier)


@router.post("/deploy")
def deploy():
    bridge = OnChainBridge()
    judge_addr, verifier_addr = _deploy_local_demo(bridge, SnarkProver())
    state["bridge"] = bridge
    state["judge_address"] = judge_addr
    state["verifier_address"] = verifier_addr
    state["registered_clients"] = []
    return {
        "judge_address": judge_addr,
        "verifier_address": verifier_addr,
        "accounts": bridge.accounts,
        "gas_report": [
            {"label": l, "gas": g, "latency_s": t} for l, g, t in bridge.gas_report.rows
        ],
    }


@router.get("/status")
def status():
    bridge = state["bridge"]
    if bridge is None:
        return {"deployed": False}
    return {
        "deployed": True,
        "judge_address": state["judge_address"],
        "verifier_address": state["verifier_address"],
        "accounts": bridge.accounts,
        "registered_clients": state["registered_clients"],
    }


class RegisterRequest(BaseModel):
    account_index: int
    stake_eth: float = 0.1


@router.post("/register-client")
def register_client(req: RegisterRequest):
    bridge = _bridge()
    from web3 import Web3

    client = bridge.accounts[req.account_index]
    receipt = bridge.register_client(client, stake_wei=Web3.to_wei(req.stake_eth, "ether"))
    if client not in state["registered_clients"]:
        state["registered_clients"].append(client)
    return {
        "client": client,
        "active": bridge.is_client_active(client),
        "gas_used": receipt.gasUsed,
        "status": receipt.status,
    }


class SubmitUpdateRequest(BaseModel):
    account_index: int
    spectral_score: float = 1.2
    is_anomalous: bool = False


@router.post("/submit-update")
def submit_update(req: SubmitUpdateRequest):
    bridge = _bridge()
    client = bridge.accounts[req.account_index]
    score = int((9.0 if req.is_anomalous else req.spectral_score) * 1e18)
    proof_hash = hashlib.sha256(f"proof-{req.account_index}".encode()).digest()
    weight_hash = hashlib.sha256(f"weights-{req.account_index}".encode()).digest()
    receipt = bridge.submit_update(client, proof_hash, score, weight_hash)
    return {"client": client, "gas_used": receipt.gasUsed, "status": receipt.status}


class SubmitWithProofRequest(BaseModel):
    account_index: int
    spectral_score: float = 1.2
    tamper: bool = False


@router.post("/submit-update-with-proof")
def submit_update_with_proof(req: SubmitWithProofRequest):
    bridge = _bridge()
    proof = state["last_snark_proof"]
    if proof is None:
        raise HTTPException(400, "No SNARK proof generated yet -- call POST /api/snark/prove first")

    pA, pB, pC, pub = proof_to_calldata(proof)
    if req.tamper:
        pA = [pA[0] ^ 1, pA[1]]

    client = bridge.accounts[req.account_index]
    weight_hash = hashlib.sha256(b"weights-onchain-proof").digest()
    score = int(req.spectral_score * 1e18)

    try:
        receipt = bridge.submit_update_with_snark_proof(
            client, pA, pB, pC, pub, spectral_score_scaled=score, weight_hash=weight_hash,
            label="submitUpdateWithSnarkProof (via API)",
        )
        return {
            "client": client, "gas_used": receipt.gasUsed, "status": receipt.status,
            "reverted": False,
        }
    except Exception as exc:  # noqa: BLE001 -- expected revert path for tampered proofs
        return {"client": client, "reverted": True, "error": str(exc)[:300]}


class SampledGroth16Request(BaseModel):
    probability_bps: Literal[0, 2000, 10000] = 2000


@router.post("/sampled-groth16")
def sampled_groth16(req: SampledGroth16Request):
    """Run one fixed-size GradientStep audit on an isolated local test chain."""
    prover = SnarkProver()
    if req.probability_bps and not all(
        path.is_file() for path in (prover.wasm_path, prover.witness_gen_js, prover.zkey_path)
    ):
        raise HTTPException(503, "Build the GradientStep wasm and zkey using fedverify/security/circuits/README.md.")

    bridge = OnChainBridge()
    _deploy_local_demo(bridge, prover if req.probability_bps else None)

    instance = build_instance(*demo_gradient_inputs(seed=1))
    statement = [int(instance.input_json[key]) for key in ("batchRoot", "w0Commit", "w1Commit", "lr")]
    aggregator, client, copier = bridge.accounts[:3]
    for account in (client, copier):
        bridge.register_client(account, stake_wei=bridge.minimum_stake_wei)
    bridge.set_audit_params(aggregator, req.probability_bps, window_blocks=20)
    # Sampled statements must start from the round's published model (w0Commit).
    bridge.set_round_model_commit(aggregator, statement[1])
    round_num = bridge.current_round()
    weight_hash = instance.w1_commit.to_bytes(32, "big")
    commit = bridge.submit_update_sampled(client, statement, 0, weight_hash)
    # A second client re-committing the same statement must be refused, or a
    # cheater could reuse a statement that someone else can already prove.
    try:
        bridge.submit_update_sampled(copier, statement, 0, weight_hash)
        replay_rejected = False
    except Exception:  # noqa: BLE001 -- expected revert
        replay_rejected = True
    bridge.mine_blocks()
    draw = bridge.draw_audit(aggregator, round_num, client)

    proof_time_s = None
    response_gas = None
    if draw["selected"]:
        started = perf_counter()
        proof = prover.generate_proof(instance.input_json)
        proof_time_s = perf_counter() - started
        p_a, p_b, p_c, _ = proof_to_calldata(proof)
        response = bridge.respond_to_audit(client, round_num, p_a, p_b, p_c, statement)
        response_gas = response.gasUsed

    return {
        "audit_probability_bps": req.probability_bps,
        "outcome": "proof_verified" if draw["selected"] else "not_selected",
        "proof_time_s": proof_time_s,
        "commit_gas": commit.gasUsed,
        "draw_gas": draw["gas_used"],
        "response_gas": response_gas,
        "replay_rejected": replay_rejected,
        "commitment": bridge.get_sampled_commitment(round_num, client),
    }


class CommitModelRequest(BaseModel):
    account_index: int = 0
    accuracy: float = 0.97
    num_clients: int = 3


@router.post("/commit-model")
def commit_model(req: CommitModelRequest):
    bridge = _bridge()
    aggregator = bridge.accounts[req.account_index]
    merkle_root = hashlib.sha256(f"model-round-{len(state['registered_clients'])}".encode()).digest()
    receipt = bridge.commit_model(aggregator, merkle_root, int(req.accuracy * 1e18), req.num_clients)
    return {
        "gas_used": receipt.gasUsed, "status": receipt.status,
        "model_history_length": bridge.get_model_history_length(),
    }


class SlashRequest(BaseModel):
    account_index: int
    aggregator_index: int = 0
    reason: str = "spectral_threshold_exceeded"


@router.post("/slash-client")
def slash_client(req: SlashRequest):
    bridge = _bridge()
    aggregator = bridge.accounts[req.aggregator_index]
    client = bridge.accounts[req.account_index]
    receipt = bridge.slash_client(aggregator, client, req.reason)
    return {
        "client": client, "gas_used": receipt.gasUsed, "status": receipt.status,
        "active_after": bridge.is_client_active(client),
    }


@router.get("/gas-report")
def gas_report():
    bridge = _bridge()
    rows = [{"label": l, "gas": g, "latency_s": t} for l, g, t in bridge.gas_report.rows]
    return {
        "rows": rows,
        "total_gas": sum(r["gas"] for r in rows),
        "total_latency_s": sum(r["latency_s"] for r in rows),
    }


# ---------------------------------------------------------------------------
# Single-weight audit: parameter-granular Merkle proof checked on-chain
# ---------------------------------------------------------------------------

_LAYERS = {
    "output": ("net.9.weight", "Output layer (10 x 128)"),
    "hidden": ("net.5.weight", "Hidden layer (128 x 128)"),
}
_TREE_CACHE = {}


def _layer_tree(layer: str):
    if layer not in _TREE_CACHE:
        import torch
        from fedverify.contracts.parameter_merkle import build_layer_merkle_tree
        from fedverify.models import MLPModel

        torch.manual_seed(0)
        model = MLPModel(input_dim=784, hidden_dim=128, output_dim=10, dropout=0.2, device=torch.device("cpu"))
        key, _ = _LAYERS[layer]
        tensor = model.get_weights()[key]
        _TREE_CACHE[layer] = (build_layer_merkle_tree(key, tensor), tensor.flatten().tolist())
    return _TREE_CACHE[layer]


class VerifyParamRequest(BaseModel):
    layer: str = "output"
    index: int = 42
    tamper: bool = False  # claim a slightly different value for that weight


@router.post("/verify-param")
def verify_param(req: VerifyParamRequest):
    from fedverify.contracts.parameter_merkle import _leaf, get_parameter_proof

    if req.layer not in _LAYERS:
        raise HTTPException(400, f"Unknown layer {req.layer!r}; choose from {sorted(_LAYERS)}")
    bridge = _bridge()
    tree, values = _layer_tree(req.layer)
    if not 0 <= req.index < len(values):
        raise HTTPException(400, f"index must be in [0, {len(values) - 1}]")

    proof = get_parameter_proof(tree, req.index)
    true_value = values[req.index]
    claimed_value = true_value + 0.01 if req.tamper else true_value
    leaf = _leaf(req.index, claimed_value) if req.tamper else proof["leaf"]

    before = len(bridge.gas_report.rows)
    ok = bridge.verify_parameter_proof_onchain(
        tree.root, req.index, leaf, proof["path"],
        label=f"verifyParameterProof(depth={len(proof['path'])})",
    )
    gas = bridge.gas_report.rows[before][1] if len(bridge.gas_report.rows) > before else None
    return {
        "layer": req.layer,
        "layer_label": _LAYERS[req.layer][1],
        "num_weights": len(values),
        "index": req.index,
        "true_value": true_value,
        "claimed_value": claimed_value,
        "root": "0x" + tree.root.hex(),
        "path_length": len(proof["path"]),
        "path": ["0x" + p.hex() for p in proof["path"]],
        "verified": bool(ok),
        "gas_used": gas,
    }
