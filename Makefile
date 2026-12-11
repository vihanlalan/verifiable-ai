.PHONY: install test benchmarks pipeline results web clean

install:
	pip install -r requirements.txt
	npm install                    # circom/snarkjs/solc tooling (root package.json)
	cd technical-website && npm install     # technical website
	cd non-technical-website && npm install # non-technical website

test:
	python scripts/mutation_test_judge.py

benchmarks:
	python -m fedverify.experiments.run_sumcheck_benchmark
	python -m fedverify.experiments.run_gas_benchmark
	python -m fedverify.experiments.run_baseline_comparison

results:
	python scripts/generate_figures.py
	python scripts/generate_results_md.py

web:
	@echo "Technical website:      python -m uvicorn backend.main:app --port 8000   and   cd technical-website && npm run dev"
	@echo "Non-technical website:  cd non-technical-website && npm run dev"

pipeline:
	python -m fedverify.experiments.run_full_pipeline

all: install test benchmarks pipeline

clean:
	rm -rf fedverify/security/circuits/build
	rm -rf checkpoints/api_pipeline_live checkpoints/api_fl_playground
	# checkpoints/full_pipeline/*.json is the recorded run the paper and website use -- not cleaned.
