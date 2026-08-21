"""Serves the already-generated Phase-2 experiment results (logs/CSVs
under results/) as JSON for the dashboard's charts -- parses the real
output files rather than re-deriving numbers by hand."""

import csv
import re
from collections import defaultdict
from pathlib import Path

from fastapi import APIRouter

router = APIRouter(prefix="/api/results", tags=["results"])

REPO_ROOT = Path(__file__).parents[2]
RESULTS_DIR = REPO_ROOT / "results"


@router.get("/baseline-comparison")
def baseline_comparison():
    log = (RESULTS_DIR / "logs" / "baseline_comparison.log").read_text(errors="ignore")
    rows = []
    for m in re.finditer(r"^\s{2}(\w+)\s+([\d.]+)\s*$", log, re.MULTILINE):
        name, acc = m.group(1), float(m.group(2))
        if name in ("plain_fedavg", "spectral", "krum", "trimmed_mean", "bulyan"):
            rows.append({"aggregator": name, "final_accuracy": acc})
    return {"rows": rows, "attack": "label_flip (1/7 malicious)"}


@router.get("/scale-test")
def scale_test():
    log = (RESULTS_DIR / "logs" / "scale_test.log").read_text(errors="ignore")
    rows = []
    for m in re.finditer(
        r"^\s{2}(\w+)\s+([\d.]+)\s+((?:c\d+:\d+/\d+,?\s*)+)$", log, re.MULTILINE
    ):
        name, acc, detection = m.group(1), float(m.group(2)), m.group(3)
        det = {}
        for cm in re.finditer(r"c(\d+):(\d+)/(\d+)", detection):
            det[f"c{cm.group(1)}"] = {"flagged": int(cm.group(2)), "total": int(cm.group(3))}
        rows.append({"aggregator": name, "final_accuracy": acc, "detection": det})
    return {"rows": rows, "num_clients": 20, "num_malicious": 3}


@router.get("/adaptive-attack-eval")
def adaptive_attack_eval():
    path = RESULTS_DIR / "logs" / "adaptive_attack_eval_v2.log"
    if not path.exists():
        path = RESULTS_DIR / "logs" / "adaptive_attack_eval.log"
    log = path.read_text(errors="ignore")
    rows = []
    for m in re.finditer(r"^\s{2}(\w+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*$", log, re.MULTILINE):
        name, acc, flagged, total = m.group(1), float(m.group(2)), int(m.group(3)), int(m.group(4))
        if name in ("naive", "norm_bounded", "adaptive_norm"):
            rows.append({
                "attack": name, "final_accuracy": acc,
                "rounds_flagged": flagged, "total_rounds": total,
                "evaded": flagged == 0,
            })
    return {"rows": rows}


@router.get("/spectral-fpr-study")
def spectral_fpr_study():
    path = RESULTS_DIR / "spectral_fpr_study.csv"
    if not path.exists():
        return {"rows": []}

    # Aggregate raw per-flag-event rows into FPR/TPR per k value.
    # A row exists only for a flagged client; absence means "not flagged".
    # We reconstruct per-(seed,k,attacked_run,round) universes from the
    # num_clients column to compute true/false positive/negative counts.
    by_k = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    seen_universe = defaultdict(set)  # (k, seed, attacked_run, round) -> client ids seen as flagged
    universe_meta = {}

    with path.open() as f:
        reader = csv.DictReader(f)
        raw_rows = list(reader)

    # Build the set of all (seed,k,attacked_run,round,num_clients) tuples,
    # since num_clients tells us how many clients existed each round.
    universes = {}
    for r in raw_rows:
        key = (r["seed"], r["k"], r["attacked_run"], r["round"])
        universes[key] = int(r["num_clients"])
        seen_universe[key].add(int(r["flagged_client_id"]))
        universe_meta[key] = r

    # is_attacker is per-flag-row; we only know attacker identity for rows
    # that appear (a client that's never flagged never appears in the CSV),
    # so this endpoint reports flag-event-level stats: for the "attacked_run"
    # runs, what fraction of flag events are the true attacker vs a false
    # positive on an honest client (the CSV's actual granularity).
    k_stats = defaultdict(lambda: {"total_flags": 0, "attacker_flags": 0, "honest_flags": 0, "attacked_rounds": 0, "clean_rounds": 0})
    round_keys_seen = defaultdict(set)
    for r in raw_rows:
        k = r["k"]
        round_keys_seen[k].add((r["seed"], r["attacked_run"], r["round"]))
        k_stats[k]["total_flags"] += 1
        if r["attacked_run"] == "True":
            if r["is_attacker"] == "True":
                k_stats[k]["attacker_flags"] += 1
            else:
                k_stats[k]["honest_flags"] += 1
        else:
            k_stats[k]["honest_flags"] += 1  # any flag on a clean run is a false positive

    rows = []
    for k, stats in sorted(k_stats.items(), key=lambda kv: float(kv[0])):
        rows.append({
            "k": float(k),
            "total_flag_events": stats["total_flags"],
            "true_attacker_flags": stats["attacker_flags"],
            "false_positive_flags": stats["honest_flags"],
        })
    return {"rows": rows, "raw_row_count": len(raw_rows)}


@router.get("/summary")
def summary():
    """One-shot bundle of everything the dashboard's overview tab needs."""
    return {
        "baseline_comparison": baseline_comparison(),
        "scale_test": scale_test(),
        "adaptive_attack_eval": adaptive_attack_eval(),
        "spectral_fpr_study": spectral_fpr_study(),
    }
