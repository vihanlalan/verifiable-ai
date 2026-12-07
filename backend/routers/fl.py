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
from fedverify.core.attackers import MaliciousClient, pairwise_flip, targeted_flip_factory
from fedverify.core.server import weighted_fedavg
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter
from fedverify.security.baseline_aggregators import (
    BulyanAggregator,
    FLTrustAggregator,
    KrumAggregator,
    MeanDirectionCosineFilter,
    StandardSVDAggregator,
    TrimmedMeanAggregator,
)

# Backdoor target used across the paper's benchmark: class 3 -> class 7.
SOURCE_LABEL, TARGET_LABEL = 3, 7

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
    _DATA_CACHE[key] = (client_loaders, eval_loader, train_dataset)
    return client_loaders, eval_loader, train_dataset


def _root_loader(train_dataset, root_size: int = 800, seed: int = 999):
    """FLTrust's small clean server-side dataset (same convention as
    run_baseline_comparison.get_root_dataset: root_size=800, random IID)."""
    from torch.utils.data import Subset

    g = torch.Generator().manual_seed(seed)
    idxs = torch.randperm(len(train_dataset), generator=g)[:root_size].tolist()
    return DataLoader(Subset(train_dataset, idxs), batch_size=64, shuffle=True)


AGGREGATORS = {
    "plain_fedavg", "spectral", "standard_svd", "krum", "trimmed_mean", "bulyan",
    "cos_defense", "fltrust",
}
ATTACKS = {
    "none", "label_flip", "label_flip_scaled", "targeted_backdoor", "norm_bounded", "adaptive_norm",
}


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
        elif req.attack == "targeted_backdoor":
            # Same config as the paper's Benchmark-2 targeted_backdoor row:
            # 3->7 flip plus a 5x final-layer logit boost, no global scaling.
            clients.append(MaliciousClient(
                client_id=i, dataloader=loader, fed_model=client_model,
                flip_fn=targeted_flip_factory(SOURCE_LABEL, TARGET_LABEL),
                scale_factor=1.0, boost_factor=5.0,
                source_label=SOURCE_LABEL, target_label=TARGET_LABEL, enable_zkp=False,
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


def _make_aggregation_fn(req: RunRequest, train_dataset=None, device=None):
    f = req.num_byzantine
    if req.aggregator == "plain_fedavg":
        return weighted_fedavg
    if req.aggregator == "spectral":
        return SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=req.spectral_k, verbose=False)
    if req.aggregator == "standard_svd":
        return StandardSVDAggregator(sensitivity=req.spectral_k, verbose=False)
    if req.aggregator == "cos_defense":
        return MeanDirectionCosineFilter(sensitivity=1.5, verbose=False)
    if req.aggregator == "fltrust":
        return FLTrustAggregator(
            root_loader=_root_loader(train_dataset), lr=req.lr,
            local_epochs=req.local_epochs, device=device, verbose=False,
        )
    if req.aggregator == "krum":
        return KrumAggregator(num_byzantine=f, verbose=False)
    if req.aggregator == "trimmed_mean":
        return TrimmedMeanAggregator(num_byzantine=f, verbose=False)
    if req.aggregator == "bulyan":
        return BulyanAggregator(num_byzantine=f, verbose=False)
    raise ValueError(f"Unknown aggregator: {req.aggregator}")


def _evaluate_asr(global_model, eval_loader, device) -> float:
    """Attack success rate: share of test-set 3s the global model now calls 7."""
    model = global_model.model.to(device).eval()
    hit = total = 0
    with torch.no_grad():
        for data, target in eval_loader:
            data, target = data.to(device), target.to(device)
            mask = target == SOURCE_LABEL
            if mask.any():
                pred = model(data[mask]).argmax(dim=1)
                hit += int((pred == TARGET_LABEL).sum().item())
                total += int(mask.sum().item())
    return hit / total if total else 0.0


def _per_client_view(agg_fn, client_ids):
    """What the defense decided about each client this round, in a shape the
    UI can render without knowing which defense ran: a score (when the
    defense has one), the threshold, and whether the client was excluded."""
    excluded, scores, threshold = None, None, None
    name = agg_fn.__class__.__name__
    if hasattr(agg_fn, "last_flagged_ids") and agg_fn.last_flagged_ids is not None:
        excluded = set(agg_fn.last_flagged_ids)
        if getattr(agg_fn, "last_scores", None) is not None:
            scores = [float(v) for v in agg_fn.last_scores.tolist()]
        threshold = getattr(agg_fn, "last_threshold", None)
    elif name == "MeanDirectionCosineFilter" and hasattr(agg_fn, "last_selected_ids"):
        excluded = set(client_ids) - set(agg_fn.last_selected_ids)
    elif name == "FLTrustAggregator" and agg_fn.last_trust_scores is not None:
        trust = dict(zip(agg_fn.last_client_ids, agg_fn.last_trust_scores.tolist()))
        excluded = {cid for cid, t in trust.items() if t <= 1e-12}
        scores = [float(trust.get(cid, 0.0)) for cid in client_ids]
    elif hasattr(agg_fn, "last_selected_ids"):  # Krum / Bulyan select-by-score
        excluded = set(client_ids) - set(agg_fn.last_selected_ids)

    if excluded is None:
        return None
    return [
        {
            "client_id": cid,
            "score": scores[i] if scores is not None and i < len(scores) else None,
            "excluded": cid in excluded,
        }
        for i, cid in enumerate(client_ids)
    ], (float(threshold) if threshold is not None else None)


def _run_job(req: RunRequest, job: Job):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client_loaders, eval_loader, train_dataset = _load_data(req.num_clients, req.dirichlet_alpha)

    global_model = _make_global_model(device)
    honest_norm = 1.0
    if req.attack in ("norm_bounded", "adaptive_norm"):
        honest_norm = _calibrate_honest_norm(client_loaders, global_model, req)
    clients = _build_clients(req, client_loaders, global_model, device, honest_norm)
    agg_fn = _make_aggregation_fn(req, train_dataset, device)
    client_ids = [c.client_id for c in clients]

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
            "asr": _evaluate_asr(global_model, eval_loader, device),
        }
        view = _per_client_view(agg_fn, client_ids)
        if view is not None:
            row["clients"], row["threshold"] = view
            row["flagged_clients"] = [c["client_id"] for c in row["clients"] if c["excluded"]]
            row["malicious_flagged"] = req.attack != "none" and req.malicious_id in row["flagged_clients"]
        job.rows.append(row)

    return {
        "final_accuracy": job.rows[-1]["accuracy"] if job.rows else None,
        "final_asr": job.rows[-1]["asr"] if job.rows else None,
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
