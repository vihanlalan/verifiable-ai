"""Live full-pipeline execution endpoint.

Runs the five FedVerify phases in a background thread and streams
per-step progress through the shared in-memory job store so the React
dashboard can poll incremental updates while the backend is working.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from fastapi import APIRouter
from pydantic import BaseModel

from backend.jobs import Job, jobs
from fedverify.contracts.blockchain_bridge import BlockchainBridge
from fedverify.core import FederatedClient, FederatedServer
from fedverify.core.attackers import MaliciousClient, targeted_flip_factory
from fedverify.core.server import weighted_fedavg
from fedverify.experiments.run_full_pipeline import CONFIG, load_data, run_traceability_audit
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter, ZKVerificationFilter
from fedverify.security.proof_of_sampling import ProofOfSampling

router = APIRouter(prefix="/api/pipeline", tags=["pipeline"])

REPO_ROOT = Path(__file__).parents[2]
# Live browser-triggered runs write to their own folder so they never
# overwrite the recorded run (checkpoints/full_pipeline/) that the paper's
# figures and the website's replay are generated from.
PIPELINE_DIR = REPO_ROOT / "checkpoints" / "api_pipeline_live"


class PipelineRunRequest(BaseModel):
    global_rounds: int = CONFIG["global_rounds"]
    local_epochs: int = CONFIG["local_epochs"]
    proof_of_sampling: bool = False


def _append(job: Job, **payload):
    job.rows.append(payload)


def _load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _run_pipeline(job: Job, req: PipelineRunRequest):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = PIPELINE_DIR / job.id
    lineage_path = run_dir / "lineage.json"

    _append(job, phase=1, stage="setup", status="running", message="Loading FEMNIST data and building the client pool")
    client_loaders, eval_loader = load_data()

    global_model = MLPModel(
        input_dim=784,
        hidden_dim=CONFIG["hidden_dim"],
        output_dim=10,
        dropout=CONFIG["dropout"],
        device=device,
    )

    malicious_id = CONFIG["malicious_id"]
    clients = []
    for client_id, loader in enumerate(client_loaders):
        client_model = global_model.clone()
        if client_id == malicious_id:
            clients.append(
                # Same sleeper attacker as run_full_pipeline.py: honest until
                # attack_start_round, then a 3->7 targeted flip scaled 50x.
                MaliciousClient(
                    client_id=client_id,
                    dataloader=loader,
                    fed_model=client_model,
                    flip_fn=targeted_flip_factory(CONFIG["source_label"], CONFIG["target_label"]),
                    scale_factor=CONFIG["scale_factor"],
                    attack_start_round=CONFIG["attack_start_round"],
                    source_label=CONFIG["source_label"],
                    target_label=CONFIG["target_label"],
                    enable_zkp=True,
                    defer_step_proofs=req.proof_of_sampling,
                )
            )
        else:
            clients.append(
                FederatedClient(
                    client_id=client_id,
                    dataloader=loader,
                    fed_model=client_model,
                    enable_zkp=True,
                    defer_step_proofs=req.proof_of_sampling,
                )
            )

    verification = "Proof of Sampling" if req.proof_of_sampling else "Tier 1 verification"
    _append(job, phase=2, stage="pipeline", status="running", message=f"Initializing {verification}, spectral filtering, and BMLP bridge")
    spectral_fn = SpectralFilter(
        base_aggregation_fn=weighted_fedavg,
        sensitivity=CONFIG["spectral_k"],
        verbose=False,
    )
    sampling = ProofOfSampling(clients, expected_lr=CONFIG["lr"]) if req.proof_of_sampling else None
    zk_filter = ZKVerificationFilter(
        base_aggregation_fn=spectral_fn,
        verbose=False,
        max_batch_size=CONFIG["batch_size"],  # per-step Tier 1 rank bound
        sampling=sampling,
    )
    bridge = BlockchainBridge(
        spectral_threshold=CONFIG["spectral_k"],
        minimum_stake=0.1,
        verbose=False,
    )

    for client_id in range(len(clients)):
        bridge.register_client(client_id=client_id, stake=1.0)

    server = FederatedServer(
        global_model=global_model,
        clients=clients,
        eval_dataloader=eval_loader,
        aggregation_fn=zk_filter,
        checkpoint_dir=str(run_dir),
    )

    history = []
    sampling_history = []
    best_accuracy = 0.0

    _append(job, phase=3, stage="training", status="running", message=f"Running {req.global_rounds} federated rounds with ZK + spectral defenses")
    for round_num in range(1, req.global_rounds + 1):
        round_log = server._run_round(
            round_num=round_num,
            local_epochs=req.local_epochs,
            lr=CONFIG["lr"],
            verbose=False,
        )
        server.history.append(round_log)
        history.append(round_log)

        accuracy = round_log["eval"].get("accuracy", 0.0)
        loss = round_log["eval"].get("loss", 0.0)
        best_accuracy = max(best_accuracy, accuracy)

        commit = bridge.commit_model(
            model_weights=global_model.get_weights(),
            round_num=round_num,
            accuracy=accuracy,
            num_clients=round_log["num_clients"],
        )

        run_dir.mkdir(parents=True, exist_ok=True)
        bridge.export_lineage_json(str(lineage_path))

        rejected = list(getattr(zk_filter, "last_rejected_ids", []))
        surviving = [cid for cid in range(len(clients)) if cid not in rejected]
        spectral_ran = sampling is None or bool(zk_filter.last_verified_ids)
        raw_scores = spectral_fn.last_scores if spectral_ran else None
        scores_by_client = {}
        if raw_scores is not None:
            scores_by_client = {cid: float(v) for cid, v in zip(surviving, raw_scores.tolist())}
        threshold = spectral_fn.last_threshold if spectral_ran else None
        sampling_fields = {}
        if sampling is not None:
            sampling_history.append(sampling.last_round)
            sampling_fields["proof_of_sampling"] = sampling.last_round

        _append(
            job,
            phase=4,
            stage="round",
            malicious_id=malicious_id,
            attack_active=round_num >= CONFIG["attack_start_round"],
            tier2_scores_by_client=scores_by_client,
            tier2_threshold=None if threshold is None else float(threshold),
            tier2_certificate_sha256=spectral_fn.round_certificate() if spectral_ran else None,
            round=round_num,
            status="running",
            accuracy=accuracy,
            loss=loss,
            zkp_rejected_ids=list(getattr(zk_filter, "last_rejected_ids", [])),
            spectral_flagged_ids=list(spectral_fn.last_flagged_ids) if spectral_ran else [],
            verified_client_ids=list(getattr(zk_filter, "last_verified_ids", [])),
            tier1_trace_by_client={
                cid: {
                    "accepted": rep["ok"],
                    "reason": rep["reason"],
                    "steps": rep["num_steps"],
                    "batch_bound": rep["batch_bound"],
                    "max_rank_by_layer": rep["max_rank_by_layer"],
                    "ceiling_by_layer": rep["ceiling_by_layer"],
                    "vacuous_layers": rep["vacuous_layers"],
                }
                for cid, rep in zk_filter.last_trace_reports.items()
            },
            bmlp_commit_hash=commit.commit_hash,
            lineage_length=len(bridge.model_lineage),
            **sampling_fields,
        )

    _append(job, phase=5, stage="audit", status="running", message="Running traceability audit on Verifier.sol")
    _, integrity_result = run_traceability_audit(output_dir=run_dir)

    lineage = _load_json(lineage_path) or []
    audit_json = _load_json(run_dir / "traceability_audit.json") or []
    bridge_stats = bridge.get_statistics()

    result = {
        "final_accuracy": history[-1]["eval"].get("accuracy", 0.0) if history else None,
        "best_accuracy": best_accuracy,
        "history": history,
        "bridge_stats": bridge_stats,
        "lineage": lineage,
        "traceability_audit": audit_json,
        "traceability_summary": {
            "entries": len(audit_json),
            "verified": sum(1 for row in audit_json if row.get("integrity_status") == "VERIFIED"),
            "broken": sum(1 for row in audit_json if row.get("integrity_status") == "BROKEN"),
            "integrity_ok": bool(integrity_result["is_valid"]) if integrity_result else None,
        },
    }
    if sampling is not None:
        result["proof_of_sampling"] = sampling_history
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "proof_of_sampling.json").write_text(json.dumps(sampling_history, indent=2), encoding="utf-8")

    _append(
        job,
        phase=5,
        stage="complete",
        status="done",
        message="Full pipeline completed",
        final_accuracy=result["final_accuracy"],
        audit_entries=len(audit_json),
        lineage_length=len(lineage),
    )

    return result


@router.post("/run")
def run_pipeline(req: PipelineRunRequest = PipelineRunRequest()):
    job_id = jobs.start("pipeline_run", lambda job: _run_pipeline(job, req))
    return {"job_id": job_id}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        return {"status": "not_found"}
    return {
        "status": job.status,
        "kind": job.kind,
        "rows": job.rows,
        "result": job.result,
        "error": job.error,
    }
