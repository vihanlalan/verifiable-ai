.PHONY: install test benchmarks pipeline results web clean

install:
	pip install -r requirements.txt
	npm install                    # circom/snarkjs/solc tooling (root package.json)
	cd frontend && npm install     # website

test:
	python scripts/mutation_test_judge.py
	python scripts/test_step_trace.py
	python scripts/test_sampling_contract.py

benchmarks:
	python -m fedverify.experiments.run_sumcheck_benchmark
	python -m fedverify.experiments.run_gas_benchmark
	python -m fedverify.experiments.run_baseline_comparison

results:
	python scripts/generate_figures.py
	python scripts/generate_results_md.py

web:
	@echo "Run in two terminals:  python -m uvicorn backend.main:app --port 8000   and   cd frontend && npm run dev"

pipeline:
	python -m fedverify.experiments.run_full_pipeline

all: install test benchmarks pipeline

clean:
	rm -rf fedverify/security/circuits/build
	rm -rf checkpoints/api_pipeline_live checkpoints/api_fl_playground
	# checkpoints/full_pipeline/*.json is the recorded run the paper and website use -- not cleaned.
