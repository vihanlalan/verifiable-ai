"""
fedverify/experiments/run_adaptive_attack_eval.py

Phase 2 (B1) -- Tests whether SpectralFilter still catches a poisoning
attacker once the attacker disguises its update's L2 norm to match
"normal-looking" honest updates, addressing the README's documented gap:
"Adaptive attacks (gradient clipping evasion, norm-bounded poisoning) are
not tested."

Three scenarios, same label-flip poisoning throughout, same SpectralFilter
defense throughout -- only the attacker's evasion strategy changes:

  naive        -- MaliciousClient, no norm disguise (the existing baseline
                   attack from run_mlp_phase2.py / run_full_pipeline.py)
  norm_bounded -- NormConstrainedMaliciousClient, clipped to a FIXED norm
                   bound estimated once up front from a clean warm-up round
  adaptive_norm-- AdaptiveNormMaliciousClient, clipped each round to the
                   LIVE median honest-update norm via a NormOracle (the
                   attacker "tracks" the population rather than guessing)

For each scenario we report: final accuracy, whether the malicious client
was ever flagged by the spectral filter, and how many rounds it evaded
detection.

Run from the project root:
    python -m fedverify.experiments.run_adaptive_attack_eval
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from fedverify.core import FederatedClient, DataPartitioner
from fedverify.core.attackers import MaliciousClient, pairwise_flip
from fedverify.core.adaptive_attackers import (
    NormConstrainedMaliciousClient,
    AdaptiveNormMaliciousClient,
    NormOracle,
    compute_median_update_norm,
)
from fedverify.core.server import weighted_fedavg
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter

CONFIG = {
    "num_clients"    : 7,
    "global_rounds"  : 8,
    "local_epochs"   : 2,
    "lr"             : 0.01,
    "hidden_dim"     : 128,
    "dropout"        : 0.2,
    "batch_size"     : 64,
    "dirichlet_alpha": 0.5,
    "malicious_id"   : 4,
    # Matches the README's documented flagship attack strength (50x
    # gradient scaling). At scale_factor=1.0 the naive attack is weak
    # enough that SpectralFilter never flags it even without any evasion,
    # which makes the norm-bounded/adaptive-evasion comparison meaningless
    # (nothing to "evade" if the naive case isn't caught either).
    "scale_factor"   : 50.0,
    "spectral_k"     : 2.0,
    "attack_start_round": 2,   # let the norm oracle warm up on round 1
    "norm_multiplier": 1.0,
}


def load_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
    labels = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])

    partitioner = DataPartitioner(
        num_clients=CONFIG["num_clients"], strategy="dirichlet", alpha=CONFIG["dirichlet_alpha"],
    )
    client_loaders, _ = partitioner.partition(
        dataset=train_dataset, labels=labels, batch_size=CONFIG["batch_size"], drop_last=True,
    )
    eval_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    return client_loaders, eval_loader


def make_global_model(device):
    return MLPModel(input_dim=784, hidden_dim=CONFIG["hidden_dim"], output_dim=10,
                     dropout=CONFIG["dropout"], device=device)


def run_naive(client_loaders, eval_loader, device):
    global_model = make_global_model(device)
    mal_id = CONFIG["malicious_id"]
    clients = []
    for i, loader in enumerate(client_loaders):
        m = global_model.clone()
        if i == mal_id:
            clients.append(MaliciousClient(
                client_id=i, dataloader=loader, fed_model=m,
                flip_fn=pairwise_flip, scale_factor=CONFIG["scale_factor"],
                attack_start_round=CONFIG["attack_start_round"],
            ))
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=m))

    spectral_fn = SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=CONFIG["spectral_k"])
    return _run(global_model, clients, eval_loader, spectral_fn, mal_id)


def run_norm_bounded(client_loaders, eval_loader, device, target_norm: float):
    global_model = make_global_model(device)
    mal_id = CONFIG["malicious_id"]
    clients = []
    for i, loader in enumerate(client_loaders):
        m = global_model.clone()
        if i == mal_id:
            clients.append(NormConstrainedMaliciousClient(
                client_id=i, dataloader=loader, fed_model=m,
                flip_fn=pairwise_flip, scale_factor=CONFIG["scale_factor"],
                attack_start_round=CONFIG["attack_start_round"],
                norm_bound=target_norm,
            ))
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=m))

    spectral_fn = SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=CONFIG["spectral_k"])
    return _run(global_model, clients, eval_loader, spectral_fn, mal_id)


def run_adaptive_norm(client_loaders, eval_loader, device, initial_norm_estimate: float):
    global_model = make_global_model(device)
    mal_id = CONFIG["malicious_id"]
    oracle = NormOracle(initial_estimate=initial_norm_estimate)
    clients = []
    for i, loader in enumerate(client_loaders):
        m = global_model.clone()
        if i == mal_id:
            clients.append(AdaptiveNormMaliciousClient(
                client_id=i, dataloader=loader, fed_model=m,
                flip_fn=pairwise_flip, scale_factor=CONFIG["scale_factor"],
                attack_start_round=CONFIG["attack_start_round"],
                norm_oracle=oracle, norm_multiplier=CONFIG["norm_multiplier"],
            ))
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=m))

    spectral_fn = SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=CONFIG["spectral_k"])
    return _run(global_model, clients, eval_loader, spectral_fn, mal_id, oracle=oracle)


def _run(global_model, clients, eval_loader, spectral_fn, mal_id, oracle=None):
    """
    Manual per-round loop (rather than FederatedServer.run) so that, when an
    oracle is supplied, it can be updated from THIS round's honest-client
    updates before the malicious client's own train() call reads it --
    modeling a fully adaptive, same-round attacker (the strongest variant).
    """
    history = []
    detection_log = []

    honest_clients = [c for c in clients if c.client_id != mal_id]
    malicious_client = next(c for c in clients if c.client_id == mal_id)

    for round_num in range(1, CONFIG["global_rounds"] + 1):
        global_weights = global_model.get_weights()

        # Base FederatedClient.train() doesn't accept round_num (only the
        # MaliciousClient subclasses used for the attacker do, to support
        # attack_start_round) -- honest clients get the 3-arg call.
        honest_updates = [
            c.train(global_weights, CONFIG["local_epochs"], CONFIG["lr"])
            for c in honest_clients
        ]

        if oracle is not None:
            oracle.update(compute_median_update_norm(honest_updates, global_model))

        mal_update = malicious_client.train(global_weights, CONFIG["local_epochs"], CONFIG["lr"], round_num)

        # Preserve original client ordering for logging consistency.
        updates_by_id = {u["client_id"]: u for u in honest_updates}
        updates_by_id[mal_id] = mal_update
        updates = [updates_by_id[c.client_id] for c in clients]

        aggregated_weights = spectral_fn(updates, global_model)
        global_model.set_weights(aggregated_weights)

        eval_metrics = global_model.evaluate(eval_loader)
        round_log = {
            "round": round_num,
            "eval": eval_metrics,
            "num_clients": len(updates),
        }
        history.append(round_log)
        print(f"  Round {round_num}: accuracy={eval_metrics.get('accuracy', 0.0):.4f}")

        detection_log.append(mal_id in spectral_fn.last_flagged_ids)

    return history, detection_log


def _estimate_honest_norm(client_loaders, device) -> float:
    """Runs one all-honest warm-up round to measure a real median update
    norm for this model/lr/data combination, instead of guessing a fixed
    target_norm -- the guess previously used (0.5) wasn't calibrated
    against actual per-round delta magnitudes and could silently make the
    norm-bounded scenario meaningless (too large to disguise anything, or
    too small to preserve attack strength)."""
    global_model = make_global_model(device)
    clients = [
        FederatedClient(client_id=i, dataloader=loader, fed_model=global_model.clone())
        for i, loader in enumerate(client_loaders)
    ]
    global_weights = global_model.get_weights()
    updates = [c.train(global_weights, CONFIG["local_epochs"], CONFIG["lr"]) for c in clients]
    norm = compute_median_update_norm(updates, global_model)
    print(f"  Calibration: estimated honest update norm = {norm:.4f}")
    return norm


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")
    client_loaders, eval_loader = load_data()

    honest_norm = _estimate_honest_norm(client_loaders, device)

    print("\n[1/3] Naive attack (no norm disguise) vs SpectralFilter")
    hist_naive, det_naive = run_naive(client_loaders, eval_loader, device)

    print("\n[2/3] Norm-bounded poisoning (fixed bound = calibrated honest norm)")
    hist_bounded, det_bounded = run_norm_bounded(client_loaders, eval_loader, device, target_norm=honest_norm)

    print("\n[3/3] Adaptive-norm evasion (tracks live honest-norm estimate)")
    hist_adaptive, det_adaptive = run_adaptive_norm(client_loaders, eval_loader, device, honest_norm)

    def summarize(name, hist, det):
        final_acc = hist[-1]["eval"]["accuracy"]
        rounds_flagged = sum(det)
        total_rounds = len(det)
        return name, final_acc, rounds_flagged, total_rounds

    rows = [
        summarize("naive", hist_naive, det_naive),
        summarize("norm_bounded", hist_bounded, det_bounded),
        summarize("adaptive_norm", hist_adaptive, det_adaptive),
    ]

    print("\n" + "=" * 70)
    print("  ADAPTIVE ATTACK EVALUATION -- vs SpectralFilter")
    print("=" * 70)
    print(f"  {'Attack':<16} {'Final Acc':>10} {'Rounds Flagged':>16} {'Total Rounds':>14}")
    print("  " + "-" * 60)
    for name, acc, flagged, total in rows:
        print(f"  {name:<16} {acc:>10.4f} {flagged:>16} {total:>14}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
