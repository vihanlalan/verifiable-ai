#!/bin/bash
set -x
PY311="/c/Users/Vidit J/AppData/Local/Programs/Python/Python311/python.exe"
cd "c:/Users/Vidit J/OneDrive/Desktop/ipd/verifiable-ai"

echo "=== [1/4] run_baseline_comparison.py ===" 
"$PY311" -m fedverify.experiments.run_baseline_comparison > results/logs/baseline_comparison.log 2>&1
echo "exit code: $?" >> results/logs/baseline_comparison.log

echo "=== [2/4] run_adaptive_attack_eval.py ===" 
"$PY311" -m fedverify.experiments.run_adaptive_attack_eval > results/logs/adaptive_attack_eval.log 2>&1
echo "exit code: $?" >> results/logs/adaptive_attack_eval.log

echo "=== [3/4] run_spectral_fpr_study.py ===" 
"$PY311" -m fedverify.experiments.run_spectral_fpr_study > results/logs/spectral_fpr_study.log 2>&1
echo "exit code: $?" >> results/logs/spectral_fpr_study.log

echo "=== [4/4] run_scale_test.py ===" 
"$PY311" -m fedverify.experiments.run_scale_test > results/logs/scale_test.log 2>&1
echo "exit code: $?" >> results/logs/scale_test.log

echo "ALL PHASE 2 EXPERIMENTS COMPLETE"
