"""Live federated-learning defense playground: runs a real multi-round
FedAvg training loop (MNIST, Dirichlet-partitioned clients) under a
chosen Byzantine-robust aggregator and a chosen attack, streaming
per-round accuracy + (when applicable) spectral anomaly scores back to
the browser via a polled job.

This is the same machinery as fedverify/experiments/run_baseline_comparison.py
and run_adaptive_attack_eval.py, just driven interactively with a smaller
default scale so a browser click returns in seconds rather than minutes.
"""

import torch
from fastapi import APIRouter
from pydantic import BaseModel
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from fedverify.core import DataPartitioner, FederatedClient, FederatedServer
from fedverify.core.adaptive_attackers import (
    AdaptiveNormMaliciousClient,
    NormConstrainedMaliciousClient,
    NormOracle,
)
from fedverify.core.attackers import MaliciousClient, pairwise_flip
from fedverify.core.server import weighted_fedavg
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter
from fedverify.security.baseline_aggregators import (
    BulyanAggregator,
    KrumAggregator,
    TrimmedMeanAggregator,
)

from backend.jobs import Job, jobs

router = APIRouter(prefix="/api/fl", tags=["fl"])

_DATA_CACHE = {}


def _load_data(num_clients: int, dirichlet_alpha: float, batch_size: int = 64):
    key = (num_clients, dirichlet_alpha, batch_size)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
    labels = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])

    partitioner = DataPartitioner(num_clients=num_clients, strategy="dirichlet", alpha=dirichlet_alpha)
    client_loaders, _ = partitioner.partition(
        dataset=train_dataset, labels=labels, batch_size=batch_size, drop_last=True,
    )
    eval_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    _DATA_CACHE[key] = (client_loaders, eval_loader)
    return client_loaders, eval_loader


AGGREGATORS = {"plain_fedavg", "spectral", "krum", "trimmed_mean", "bulyan"}
ATTACKS = {"none", "label_flip", "label_flip_scaled", "norm_bounded", "adaptive_norm"}


class RunRequest(BaseModel):
    num_clients: int = 7
    global_rounds: int = 6
    local_epochs: int = 1
    lr: float = 0.01
    dirichlet_alpha: float = 0.5
    aggregator: str = "spectral"
    attack: str = "label_flip_scaled"
    malicious_id: int = 4
    spectral_k: float = 2.0
    num_byzantine: int = 1
    scale_factor: float = 50.0


def _make_global_model(device):
    return MLPModel(input_dim=784, hidden_dim=128, output_dim=10, dropout=0.2, device=device)


def _calibrate_honest_norm(client_loaders, global_model, req: RunRequest) -> float:
    """One all-honest warm-up round to measure a real median update norm
    for this model/lr/data combo, so norm-bounded attacks disguise
    themselves against a calibrated bound rather than a guessed constant
    (mirrors run_adaptive_attack_eval.py's _estimate_honest_norm)."""
    from fedverify.core.adaptive_attackers import compute_median_update_norm

    warm_clients = [
        FederatedClient(client_id=i, dataloader=loader, fed_model=global_model.clone())
        for i, loader in enumerate(client_loaders)
    ]
    global_weights = global_model.get_weights()
    updates = [c.train(global_weights, req.local_epochs, req.lr) for c in warm_clients]
    return compute_median_update_norm(updates, global_model)


def _build_clients(req: RunRequest, client_loaders, global_model, device, honest_norm: float = 1.0):
    clients = []
    oracle = NormOracle(initial_estimate=honest_norm) if req.attack == "adaptive_norm" else None

    for i, loader in enumerate(client_loaders):
        client_model = global_model.clone()
        if i != req.malicious_id or req.attack == "none":
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=client_model))
            continue

        if req.attack == "label_flip":
            clients.append(MaliciousClient(
                client_id=i, dataloader=loader, fed_model=client_model,
                flip_fn=pairwise_flip, scale_factor=1.0, enable_zkp=False,
            ))
        elif req.attack == "label_flip_scaled":
            clients.append(MaliciousClient(
                client_id=i, dataloader=loader, fed_model=client_model,
                flip_fn=pairwise_flip, scale_factor=req.scale_factor, enable_zkp=False,
            ))
        elif req.attack == "norm_bounded":
            clients.append(NormConstrainedMaliciousClient(
                client_id=i, dataloader=loader, fed_model=client_model,
                flip_fn=pairwise_flip, norm_bound=honest_norm, enable_zkp=False,
            ))
        elif req.attack == "adaptive_norm":
            clients.append(AdaptiveNormMaliciousClient(
                client_id=i, dataloader=loader, fed_model=client_model,
                flip_fn=pairwise_flip, norm_oracle=oracle, enable_zkp=False,
            ))
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=client_model))
    return clients


def _make_aggregation_fn(req: RunRequest):
    f = req.num_byzantine
    if req.aggregator == "plain_fedavg":
        return weighted_fedavg
    if req.aggregator == "spectral":
        return SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=req.spectral_k, verbose=False)
    if req.aggregator == "krum":
        return KrumAggregator(num_byzantine=f)
    if req.aggregator == "trimmed_mean":
        return TrimmedMeanAggregator(num_byzantine=f)
    if req.aggregator == "bulyan":
        return BulyanAggregator(num_byzantine=f)
    raise ValueError(f"Unknown aggregator: {req.aggregator}")


def _run_job(req: RunRequest, job: Job):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client_loaders, eval_loader = _load_data(req.num_clients, req.dirichlet_alpha)

    global_model = _make_global_model(device)
    honest_norm = 1.0
    if req.attack in ("norm_bounded", "adaptive_norm"):
        honest_norm = _calibrate_honest_norm(client_loaders, global_model, req)
    clients = _build_clients(req, client_loaders, global_model, device, honest_norm)
    agg_fn = _make_aggregation_fn(req)

    server = FederatedServer(
        global_model=global_model, clients=clients, eval_dataloader=eval_loader,
        aggregation_fn=agg_fn, checkpoint_dir="./checkpoints/api_fl_playground",
    )

    for round_num in range(1, req.global_rounds + 1):
        round_log = server._run_round(round_num, req.local_epochs, req.lr, verbose=False)
        row = {
            "round": round_num,
            "accuracy": round_log["eval"].get("accuracy", 0.0),
            "loss": round_log["eval"].get("loss", 0.0),
        }
        if isinstance(agg_fn, SpectralFilter):
            row["flagged_clients"] = list(agg_fn.last_flagged_ids)
            row["malicious_flagged"] = req.malicious_id in agg_fn.last_flagged_ids
        job.rows.append(row)

    return {
        "final_accuracy": job.rows[-1]["accuracy"] if job.rows else None,
        "aggregator": req.aggregator,
        "attack": req.attack,
        "malicious_id": req.malicious_id if req.attack != "none" else None,
        "calibrated_honest_norm": honest_norm if req.attack in ("norm_bounded", "adaptive_norm") else None,
    }


@router.post("/run")
def run(req: RunRequest):
    if req.aggregator not in AGGREGATORS:
        raise ValueError(f"Unknown aggregator: {req.aggregator}")
    if req.attack not in ATTACKS:
        raise ValueError(f"Unknown attack: {req.attack}")

    job_id = jobs.start("fl_run", lambda job: _run_job(req, job))
    return {"job_id": job_id}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        return {"status": "not_found"}
    return {
        "status": job.status, "kind": job.kind, "rows": job.rows,
        "result": job.result, "error": job.error,
    }


@router.get("/options")
def options():
    return {"aggregators": sorted(AGGREGATORS), "attacks": sorted(ATTACKS)}
