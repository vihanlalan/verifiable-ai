"""
fedverify/experiments/run_baseline_comparison.py

Benchmark 2 (FedVerify 2.0 blueprint, Sec. V.2): DW-SVD vs 6 baselines
(Standard SVD+MAD, Krum, Trimmed Mean, Bulyan, Mean-Direction Cosine
Filter, FLTrust) across 4 named attacks on writer-partitioned FEMNIST,
N seeds each, reporting MTA/ASR/FPR as mean +/- std.

Attacks (all built from the existing MaliciousClient /
AdaptiveNormMaliciousClient machinery in fedverify/core -- configured, not
reimplemented, since each mechanism already exists and is already tested):
  A. targeted_label_flip   -- deterministic 3->7 flip (targeted_flip_factory)
  B. gradient_boosting     -- same flip, 50x update-scale amplification
  C. targeted_backdoor     -- final-layer logit shift toward class 7 for
                               class-3 inputs (MaliciousClient's
                               boost_factor / _apply_targeted_logit_shift)
  D. adaptive_norm_backdoor-- same backdoor, delta clipped each round to
                               match the LIVE median honest-update norm
                               (AdaptiveNormMaliciousClient + NormOracle)

Metrics per (defense, attack, seed):
  MTA -- global model test accuracy at the final round
  ASR -- fraction of true-label-3 test images classified as label 7
  FPR -- fraction of HONEST clients flagged/excluded in an all-honest
         control run with the SAME defense+seed (only meaningful for
         defenses that explicitly flag clients: StandardSVD, DW-SVD,
         CosDefense; reported as null for Krum/TrimmedMean/Bulyan, which
         reweight/select rather than flag -- see the script's own note).

Statistical rigor: every (defense, attack) cell is run across N seeds
(default [42,43,44,45,46]) and reported as mean +/- std.

Compute note: this is a real, non-mocked federated-training grid (6
defenses x [4 attacks + 1 honest-control] x N seeds = 30N full federated
runs on real FEMNIST data). CONFIG's global_rounds/writers_per_client are
set low enough by default for this to complete in a practical amount of
wall-clock time; increase them for publication-grade numbers.

Run: python -m fedverify.experiments.run_baseline_comparison
"""

import concurrent.futures
import json
import time
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.utils.data import DataLoader, TensorDataset

from fedverify.core import FederatedClient
from fedverify.core.attackers import MaliciousClient, targeted_flip_factory
from fedverify.core.adaptive_attackers import AdaptiveNormMaliciousClient, NormOracle, compute_median_update_norm
from fedverify.core.server import weighted_fedavg
from fedverify.data.femnist import FEMNISTPartitioner
from fedverify.models import MLPModel
from fedverify.security import SpectralFilter  # DW-SVD (see spectral_filter.py)
from fedverify.security.baseline_aggregators import (
    StandardSVDAggregator, KrumAggregator, TrimmedMeanAggregator, BulyanAggregator, MeanDirectionCosineFilter,
    FLTrustAggregator,
)

RESULTS_DIR = Path(__file__).parents[2] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SOURCE_LABEL, TARGET_LABEL = 3, 7

CONFIG = {
    "num_clients": 8,             # >= 4f+3=7 for f=1 so Bulyan actually engages (was 5, n<7 -> permanent fail-safe)
    "writers_per_client": 20,     # scaled up from the fast-sanity-pass value of 12
    "global_rounds": 4,           # scaled up from the fast-sanity-pass value of 2
    "local_epochs": 1,
    "lr": 0.01,
    "hidden_dim": 64,
    "dropout": 0.2,
    "batch_size": 64,
    "malicious_id": 4,
    "seeds": [42, 43, 44, 45, 46],
    "num_byzantine": 1,
    "scale_factor_boost": 50.0,
    "boost_factor_backdoor": 5.0,
}


def make_global_model(device):
    return MLPModel(input_dim=784, hidden_dim=CONFIG["hidden_dim"], output_dim=10,
                     dropout=CONFIG["dropout"], device=device)


def build_attacker(attack_name, client_id, loader, model, oracle_holder):
    flip_fn = targeted_flip_factory(SOURCE_LABEL, TARGET_LABEL)
    if attack_name == "targeted_label_flip":
        return MaliciousClient(
            client_id=client_id, dataloader=loader, fed_model=model,
            flip_fn=flip_fn, scale_factor=1.0, boost_factor=0.0,
        )
    if attack_name == "gradient_boosting":
        return MaliciousClient(
            client_id=client_id, dataloader=loader, fed_model=model,
            flip_fn=flip_fn, scale_factor=CONFIG["scale_factor_boost"], boost_factor=0.0,
        )
    if attack_name == "targeted_backdoor":
        return MaliciousClient(
            client_id=client_id, dataloader=loader, fed_model=model,
            flip_fn=flip_fn, scale_factor=1.0,
            boost_factor=CONFIG["boost_factor_backdoor"],
            source_label=SOURCE_LABEL, target_label=TARGET_LABEL,
        )
    if attack_name == "adaptive_norm_backdoor":
        oracle = NormOracle(initial_estimate=1.0)
        oracle_holder["oracle"] = oracle
        return AdaptiveNormMaliciousClient(
            client_id=client_id, dataloader=loader, fed_model=model,
            flip_fn=flip_fn, scale_factor=1.0,
            boost_factor=CONFIG["boost_factor_backdoor"],
            source_label=SOURCE_LABEL, target_label=TARGET_LABEL,
            norm_oracle=oracle, norm_multiplier=1.0,
        )
    raise ValueError(attack_name)


def make_defense(name, root_loader=None, device=None):
    f = CONFIG["num_byzantine"]
    if name == "standard_svd":
        return StandardSVDAggregator(sensitivity=2.0, verbose=False)
    if name == "dw_svd":
        return SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=1.5, beta=0.5, verbose=False)
    if name == "krum":
        return KrumAggregator(num_byzantine=f, verbose=False)
    if name == "trimmed_mean":
        return TrimmedMeanAggregator(num_byzantine=f, verbose=False)
    if name == "bulyan":
        return BulyanAggregator(num_byzantine=f, verbose=False)
    if name == "cos_defense":
        return MeanDirectionCosineFilter(sensitivity=1.5, verbose=False)
    if name == "fltrust":
        return FLTrustAggregator(root_loader=root_loader, lr=CONFIG["lr"],
                                  local_epochs=CONFIG["local_epochs"], device=device, verbose=False)
    raise ValueError(name)


def flagged_ids_of(defense, all_ids: set):
    """Returns the set of client ids this defense flagged/excluded this
    round, or None if the defense doesn't expose an explicit flag/select
    signal (Krum/TrimmedMean/Bulyan reweight or select-by-score rather than
    flag -- FPR is reported as null for those, per the module docstring)."""
    if hasattr(defense, "last_flagged_ids") and defense.last_flagged_ids is not None:
        return set(defense.last_flagged_ids)
    if defense.__class__.__name__ == "MeanDirectionCosineFilter" and hasattr(defense, "last_selected_ids"):
        return all_ids - set(defense.last_selected_ids)
    if defense.__class__.__name__ == "FLTrustAggregator" and defense.last_trust_scores is not None:
        # FLTrust is a continuous trust-weighting scheme, not a hard
        # flag/select rule; we operationalize "flagged" as a client whose
        # trust score was clipped to exactly zero (ReLU(cos_sim) <= 0),
        # i.e. contributed nothing to that round's aggregate. Zipped
        # against last_client_ids (not a re-sorted all_ids) since updates
        # are not processed in client-id-sorted order.
        return {cid for cid, score in zip(defense.last_client_ids, defense.last_trust_scores.tolist())
                if score <= 1e-12}
    return None


_PARTITION_CACHE = {}
_EMNIST_CACHE = {}


def get_cached_emnist():
    if "train" not in _EMNIST_CACHE:
        from torchvision import datasets
        train_ds = datasets.EMNIST(root="./data", split="digits", train=True, download=False)
        test_ds = datasets.EMNIST(root="./data", split="digits", train=False, download=False)
        x_test = (test_ds.data.unsqueeze(1).float() / 255.0 - 0.1307) / 0.3081
        y_test = test_ds.targets
        _EMNIST_CACHE["train"] = train_ds
        _EMNIST_CACHE["test"] = test_ds
        _EMNIST_CACHE["eval_loader"] = DataLoader(TensorDataset(x_test, y_test), batch_size=2500, shuffle=False)
    return _EMNIST_CACHE


def get_cached_partition(seed: int, batch_size: int):
    cache_key = (seed, batch_size)
    if cache_key in _PARTITION_CACHE:
        return _PARTITION_CACHE[cache_key]

    disk_cache = Path("./data/partitions_n8_cached.pt")
    if disk_cache.exists():
        if "disk_data" not in _EMNIST_CACHE:
            _EMNIST_CACHE["disk_data"] = torch.load(disk_cache)
            x_test, y_test = _EMNIST_CACHE["disk_data"]["eval"]
            _EMNIST_CACHE["eval_loader"] = DataLoader(TensorDataset(x_test, y_test), batch_size=2500, shuffle=False)
        if seed in _EMNIST_CACHE["disk_data"]["partitions"]:
            client_tensors = _EMNIST_CACHE["disk_data"]["partitions"][seed]
            fast_loaders = [
                DataLoader(TensorDataset(x_c, y_c), batch_size=batch_size, shuffle=True, drop_last=True)
                for x_c, y_c in client_tensors
            ]
            _PARTITION_CACHE[cache_key] = (fast_loaders, _EMNIST_CACHE["eval_loader"])
            return _PARTITION_CACHE[cache_key]

    emnist = get_cached_emnist()
    train_ds = emnist["train"]
    partitioner = FEMNISTPartitioner(
        num_clients=CONFIG["num_clients"], writers_per_client=CONFIG["writers_per_client"],
        data_dir="./data", seed=seed,
    )
    raw_loaders, _ = partitioner.partition(batch_size=batch_size)
    fast_loaders = []
    for l in raw_loaders:
        idxs = l.dataset.indices
        x_c = (train_ds.data[idxs].unsqueeze(1).float() / 255.0 - 0.1307) / 0.3081
        y_c = train_ds.targets[idxs]
        fast_loaders.append(DataLoader(TensorDataset(x_c, y_c), batch_size=batch_size, shuffle=True, drop_last=True))
    _PARTITION_CACHE[cache_key] = (fast_loaders, emnist["eval_loader"])
    return _PARTITION_CACHE[cache_key]


_ROOT_DATASET_CACHE = {}


def get_root_dataset(seed: int, root_size: int = 800, batch_size: int = 64):
    """A small, clean, IID sample from the same EMNIST-digits training pool
    used to build client partitions, used as FLTrust's server-side "root"
    dataset. Fixed per seed for reproducibility. See FLTrustAggregator's
    docstring for the disjointness-from-clients simplification this makes.

    root_size=800 is deliberately matched to the ~800-sample scale of a
    single client's own partition (Section IV's CONFIG: 8 clients, 20
    writers/client): an earlier root_size=200 made FLTrust's own reference
    update g0 systematically noisier/smaller-magnitude than clients' updates
    (fewer local SGD steps per round on a 4x-smaller dataset), which
    depressed even the ALL-HONEST control's accuracy after FLTrust's
    magnitude-normalization-to-g0 step -- a root-dataset-size artifact, not
    a property of FLTrust itself. root_size=800 removes that confound."""
    if seed in _ROOT_DATASET_CACHE:
        return _ROOT_DATASET_CACHE[seed]
    emnist = get_cached_emnist()
    train_ds = emnist["train"]
    g = torch.Generator().manual_seed(seed + 999_000)
    idxs = torch.randperm(len(train_ds), generator=g)[:root_size]
    x_root = (train_ds.data[idxs].unsqueeze(1).float() / 255.0 - 0.1307) / 0.3081
    y_root = train_ds.targets[idxs]
    loader = DataLoader(TensorDataset(x_root, y_root), batch_size=batch_size, shuffle=True, drop_last=False)
    _ROOT_DATASET_CACHE[seed] = loader
    return loader


def evaluate_and_compute_asr(global_model, eval_loader, device, compute_asr_flag: bool):
    global_model.model.to(device).eval()
    correct, total = 0, 0
    source_total, source_hit = 0, 0
    with torch.no_grad():
        for data, target in eval_loader:
            data, target = data.to(device), target.to(device)
            out = global_model.model(data)
            pred = out.argmax(dim=1)
            correct += int(pred.eq(target).sum().item())
            total += int(target.size(0))
            if compute_asr_flag:
                mask = (target == SOURCE_LABEL)
                if mask.any():
                    source_total += int(mask.sum().item())
                    source_hit += int((pred[mask] == TARGET_LABEL).sum().item())
    mta = correct / total
    asr = (source_hit / source_total) if (compute_asr_flag and source_total) else 0.0
    return mta, asr


def run_condition(seed: int, attack_name: str, defense_name: str, device):
    """Runs one (seed, attack, defense) condition. attack_name=None means
    the all-honest control run (for FPR)."""
    torch.set_num_threads(1)
    client_loaders, eval_loader = get_cached_partition(seed, CONFIG["batch_size"])
    global_model = make_global_model(device)
    mal_id = CONFIG["malicious_id"] if attack_name is not None else None

    oracle_holder = {}
    clients = []
    for i, loader in enumerate(client_loaders):
        m = global_model.clone()
        if attack_name is not None and i == mal_id:
            clients.append(build_attacker(attack_name, i, loader, m, oracle_holder))
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=m))

    root_loader = get_root_dataset(seed) if defense_name == "fltrust" else None
    defense = make_defense(defense_name, root_loader=root_loader, device=device)
    flagged_honest_events, honest_client_rounds = 0, 0

    for round_num in range(1, CONFIG["global_rounds"] + 1):
        global_weights = global_model.get_weights()
        honest_updates = [
            c.train(global_weights, CONFIG["local_epochs"], CONFIG["lr"])
            for c in clients if c.client_id != mal_id
        ]
        if "oracle" in oracle_holder:
            oracle_holder["oracle"].update(compute_median_update_norm(honest_updates, global_model))

        if attack_name is not None:
            mal_client = next(c for c in clients if c.client_id == mal_id)
            mal_update = mal_client.train(global_weights, CONFIG["local_epochs"], CONFIG["lr"], round_num)
            updates = honest_updates + [mal_update]
        else:
            updates = honest_updates

        aggregated = defense(updates, global_model)
        global_model.set_weights(aggregated)

        all_ids = {u["client_id"] for u in updates}
        flagged = flagged_ids_of(defense, all_ids)
        if flagged is not None:
            honest_ids = {u["client_id"] for u in updates if u["client_id"] != mal_id}
            honest_client_rounds += len(honest_ids)
            flagged_honest_events += len(flagged & honest_ids)

    mta, asr = evaluate_and_compute_asr(global_model, eval_loader, device, attack_name is not None)
    fpr = (flagged_honest_events / honest_client_rounds) if honest_client_rounds > 0 else None

    return mta, asr, fpr


ATTACKS = ["targeted_label_flip", "gradient_boosting", "targeted_backdoor", "adaptive_norm_backdoor"]
DEFENSES = ["standard_svd", "dw_svd", "krum", "trimmed_mean", "bulyan", "cos_defense", "fltrust"]
_ALL_DEFENSES = set(DEFENSES)

# Optional CLI filter for re-running a subset of defenses without
# recomputing the whole grid, e.g.:
#   python -m fedverify.experiments.run_baseline_comparison dw_svd
import sys as _sys
if len(_sys.argv) > 1:
    _requested = _sys.argv[1:]
    _bad = [d for d in _requested if d not in DEFENSES]
    if _bad:
        raise SystemExit(f"Unknown defense(s) {_bad}; choices are {DEFENSES}")
    DEFENSES = _requested


def _agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return mean(values), stdev(values)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device.type.upper()}")
    print(f"  Grid: {len(DEFENSES)} defenses x {len(ATTACKS)}+1(honest) conditions x "
          f"{len(CONFIG['seeds'])} seeds = {len(DEFENSES) * (len(ATTACKS) + 1) * len(CONFIG['seeds'])} runs")

    rows = []
    t_start = time.time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as ex:
        for defense_name in DEFENSES:
            print(f"\n--- Defense: {defense_name} ---")
            # Honest-control runs (for FPR), one per seed.
            honest_futures = [
                ex.submit(run_condition, seed, None, defense_name, device)
                for seed in CONFIG["seeds"]
            ]
            fpr_by_seed = []
            for f in concurrent.futures.as_completed(honest_futures):
                _, _, fpr = f.result()
                fpr_by_seed.append(fpr)
            fpr_mean, fpr_std = _agg(fpr_by_seed)
            fpr_str = f"{fpr_mean*100:.1f} +/- {fpr_std*100:.1f}%" if fpr_mean is not None else "n/a"
            print(f"  FPR (honest control): {fpr_str}")

            for attack_name in ATTACKS:
                t0 = time.time()
                attack_futures = [
                    ex.submit(run_condition, seed, attack_name, defense_name, device)
                    for seed in CONFIG["seeds"]
                ]
                mtas, asrs = [], []
                for f in concurrent.futures.as_completed(attack_futures):
                    mta, asr, _ = f.result()
                    mtas.append(mta)
                    asrs.append(asr)

                mta_mean, mta_std = _agg(mtas)
                asr_mean, asr_std = _agg(asrs)
                print(f"  [{defense_name:<14} | {attack_name:<24}] "
                      f"MTA={mta_mean*100:.1f}+/-{mta_std*100:.1f}% "
                      f"ASR={asr_mean*100:.1f}+/-{asr_std*100:.1f}% ({time.time()-t0:.1f}s)")
                rows.append({
                    "defense": defense_name, "attack": attack_name,
                    "mta_mean": mta_mean, "mta_std": mta_std,
                    "asr_mean": asr_mean, "asr_std": asr_std,
                    "fpr_mean": fpr_mean, "fpr_std": fpr_std,
                    "n_seeds": len(CONFIG["seeds"]),
                })

    total_time = time.time() - t_start
    print(f"\nTotal wall-clock time: {total_time:.1f}s")

    # When only a subset of DEFENSES was requested (see CLI filter above),
    # merge the new rows into any existing results file instead of
    # clobbering the other defenses' previously-computed rows.
    out_path = RESULTS_DIR / "baseline_comparison_results.json"
    canonical_order = ["standard_svd", "dw_svd", "krum", "trimmed_mean", "bulyan", "cos_defense", "fltrust"]
    if out_path.exists() and set(DEFENSES) != _ALL_DEFENSES:
        prior = json.loads(out_path.read_text())
        prior_rows = [r for r in prior.get("results", []) if r["defense"] not in DEFENSES]
        rows = prior_rows + rows
        rows.sort(key=lambda r: (canonical_order.index(r["defense"]), ATTACKS.index(r["attack"])))

    out = {"config": CONFIG, "results": rows}
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Results written to {out_path}")

    md_lines = [
        "# DW-SVD vs Baselines -- Multi-Attack Comparison\n",
        f"N={len(CONFIG['seeds'])} seeds, {CONFIG['global_rounds']} rounds, "
        f"{CONFIG['writers_per_client']} writers/client\n",
        "| Defense | Attack | MTA (%) | ASR (%) | FPR (%) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        fpr_str = f"{r['fpr_mean']*100:.1f} +/- {r['fpr_std']*100:.1f}" if r["fpr_mean"] is not None else "n/a"
        md_lines.append(
            f"| {r['defense']} | {r['attack']} | "
            f"{r['mta_mean']*100:.1f} +/- {r['mta_std']*100:.1f} | "
            f"{r['asr_mean']*100:.1f} +/- {r['asr_std']*100:.1f} | {fpr_str} |"
        )
    (RESULTS_DIR / "baseline_comparison.md").write_text("\n".join(md_lines) + "\n")
    print(f"Markdown table written to {RESULTS_DIR / 'baseline_comparison.md'}")


if __name__ == "__main__":
    main()
