"""Serves the measured experiment artifacts (results/*.json and the
recorded full-pipeline run under checkpoints/full_pipeline/) to the website,
reading the real output files rather than re-deriving numbers by hand."""

import json
from pathlib import Path

from fastapi import APIRouter

router = APIRouter(prefix="/api/results", tags=["results"])

REPO_ROOT = Path(__file__).parents[2]
RESULTS_DIR = REPO_ROOT / "results"


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/paper-summary")
def paper_summary():
    """The measured artifacts behind the paper's tables: the 175-run defense
    benchmark, the Tensor-SumCheck vs Groth16 benchmark, the gas report, and
    the real per-round telemetry and BMLP lineage of the 5-round full-pipeline run."""
    return {
        "baseline_comparison": _read_json(RESULTS_DIR / "baseline_comparison_results.json"),
        "sumcheck_benchmark": _read_json(RESULTS_DIR / "sumcheck_benchmark.json"),
        "gas_report": _read_json(RESULTS_DIR / "gas_report.json"),
        "pipeline_telemetry": _read_json(REPO_ROOT / "checkpoints" / "full_pipeline" / "run_telemetry.json"),
        "pipeline_lineage": _read_json(REPO_ROOT / "checkpoints" / "full_pipeline" / "lineage.json"),
    }
