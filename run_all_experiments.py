"""
run_all_experiments.py

Master experiment runner for FedVerify 2.0. Runs, in order:
  1. scripts/mutation_test_judge.py       -- DL-TV compiler dominance check (optimizer ON/OFF)
  2. fedverify/experiments/run_sumcheck_benchmark.py -- Tensor-SumCheck vs Groth16
  3. fedverify/experiments/run_gas_benchmark.py       -- real EVM gas accounting
  4. fedverify/experiments/run_baseline_comparison.py -- DW-SVD vs 5 baselines, N=5 seeds, 4 attacks
  5. fedverify/experiments/run_full_pipeline.py        -- end-to-end 5-phase pipeline
  6. scripts/generate_results_md.py                    -- rebuild results/RESULTS.md from the artifacts

Each step's pass/fail and wall-clock time is reported in a final summary.
Exit code is non-zero if any step fails, so this is safe to run in CI.

Run: python run_all_experiments.py [--skip STEP ...] [--only STEP ...]
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).parent

STEPS = [
    ("mutation_dl_tv", [sys.executable, "scripts/mutation_test_judge.py"]),
    ("sumcheck_benchmark", [sys.executable, "-m", "fedverify.experiments.run_sumcheck_benchmark"]),
    ("gas_benchmark", [sys.executable, "-m", "fedverify.experiments.run_gas_benchmark"]),
    ("baseline_comparison", [sys.executable, "-m", "fedverify.experiments.run_baseline_comparison"]),
    ("full_pipeline", [sys.executable, "-m", "fedverify.experiments.run_full_pipeline"]),
    ("results_md", [sys.executable, "scripts/generate_results_md.py"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", nargs="*", default=[], help="step names to skip")
    parser.add_argument("--only", nargs="*", default=None, help="run only these step names")
    args = parser.parse_args()

    steps = STEPS
    if args.only:
        steps = [s for s in steps if s[0] in args.only]
    steps = [s for s in steps if s[0] not in args.skip]

    results = []
    for name, cmd in steps:
        print(f"\n{'#' * 70}\n# RUNNING: {name}\n{'#' * 70}")
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
        elapsed = time.time() - t0
        ok = proc.returncode == 0
        results.append((name, ok, elapsed))
        status = "PASS" if ok else "FAIL"
        print(f"# {name}: {status} ({elapsed:.1f}s, exit={proc.returncode})")

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for name, ok, elapsed in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<24} {elapsed:>8.1f}s")

    overall = all(ok for _, ok, _ in results)
    print(f"\n{'ALL STEPS PASSED' if overall else 'SOME STEPS FAILED'}")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
