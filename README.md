<div align="center">

# FedVerify 2.0 — Three-Tier Verification for Federated Learning

**Algebraic consistency checking · robust spectral anomaly detection · on-chain enforcement**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch)](https://pytorch.org)
[![Solidity](https://img.shields.io/badge/Solidity-0.8-363636?logo=solidity)](https://soliditylang.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## The problem

In federated learning, hospitals, banks or devices train a shared model without sharing raw data. The server therefore can't see how any client produced its update. One malicious client can scale a poisoned update 50× to take over the model, or plant a targeted backdoor (e.g. "3 → 7"), and standard FL leaves no audit trail.

FedVerify 2.0 passes every update through three independent tiers:

| Tier | Question it answers | Mechanism |
|------|---------------------|-----------|
| **1 · Receipt check** | Could this update have come from real training? | **Tensor-SumCheck**: setup-free, Fiat–Shamir sum-check argument, applied **per mini-batch step**: every step's gradient must have rank ≤ the server's batch size (64, below the 128-wide layers), replaying the optimizer over those gradients must reproduce the submitted weights, and Fiat–Shamir-sampled steps carry full sum-check proofs. **Groth16** zk-SNARK (91,074 constraints) as the escalation path. |
| **2 · Peer filter** | Is this update pulling the model where nobody else is? | **DW-SVD**: distribution-whitened SVD projection with a median/MAD threshold (immune to the "self-masking" failure of mean/std yardsticks) and a heterogeneity discount for honest non-IID clients. |
| **3 · Blockchain judge** | Can anyone rewrite what happened, or cheat without consequence? | **FedVerifyJudge** on an EVM (py-evm): staking + slashing, on-chain Groth16 verification, BMLP hash-chained model lineage, and per-parameter Merkle proofs for single-weight disputes. |
| **Compiler audit** | Do the compiled contract's security gates still guard every storage write? | Dominator-tree **gate-dominance** analysis on disassembled EVM bytecode, validated by **mutation testing** (gates deliberately deleted). |

```
client update ──► Tier 1: Tensor-SumCheck ──(suspicious)──► Groth16 escalation
                       │ pass
                       ▼
                 Tier 2: DW-SVD (median/MAD) ──► drops outliers ──► weighted FedAvg
                                                                        │
                 Tier 3: FedVerifyJudge ◄── commitModel / slashClient ◄─┘
                         (stake, slash, BMLP lineage, Merkle parameter proofs)
```

---

## Headline results

All numbers below are read from the committed result files. Full write-up: [`results/RESULTS.md`](results/RESULTS.md) and [`paper/main.tex`](paper/main.tex).

**Tier 1, same statement** ([`results/sumcheck_benchmark.json`](results/sumcheck_benchmark.json)): Tensor-SumCheck proves in **2.9 ms** vs **23.36 s** for Groth16 on the identical 8→4→2 SGD step. Tensor-SumCheck is **not** zero-knowledge; Groth16 is. Scaling sweep: a 1M-parameter layer proves in 2.40 s with a ~1.8 KB core proof.

**Tier 2, 175-run grid** ([`results/baseline_comparison_results.json`](results/baseline_comparison_results.json)): 8 clients, 1 attacker, 7 defenses × (4 attacks + all-honest control) × 5 seeds on EMNIST-digits, partitioned with synthetic writer profiles that approximate FEMNIST statistics.

| Defense | Honest clients excluded | ASR: label flip | ASR: 50× boost | ASR: backdoor | ASR: adaptive-norm backdoor |
|---|---|---|---|---|---|
| Standard SVD | 35.6% | 5.6% | 1.7% | 2.2% | 2.5% |
| **DW-SVD (ours)** | **7.5%** | 4.2% | 1.6% | **59.6%** | 21.1% |
| Krum | n/a | 2.1% | 2.0% | 1.2% | 3.2% |
| Trimmed Mean | n/a | 3.6% | 2.8% | 6.7% | 2.7% |
| Bulyan | n/a | 2.1% | 1.2% | 1.8% | 1.6% |
| CosDefense | 10.6% | 4.0% | 37.6% | 2.0% | 1.6% |
| FLTrust (needs clean server data) | 0.0% | 3.3% | 4.7% | 97.7% | 90.7% |

DW-SVD cuts false exclusions of honest heterogeneous clients from 35.6% to 7.5%. **It is weak and high-variance against the final-layer backdoor** (59.6% ± 52.7%), where Bulyan and Trimmed Mean are much stronger.

**End-to-end 5-round run** ([`checkpoints/full_pipeline/run_telemetry.json`](checkpoints/full_pipeline/run_telemetry.json)): 5 clients on real LEAF-style writer partitions, client 4 a sleeper that switches to a 50×-scaled 3→7 flip in round 5.

| Round | Accuracy | Tier-2 outcome |
|---|---|---|
| 1 | 90.34% | honest client 0 excluded (false positive) |
| 2 | 92.90% | honest client 0 excluded (false positive) |
| 3 | 93.82% | honest client 0 excluded (false positive) |
| 4 | 94.58% | honest client 0 excluded (false positive) |
| 5 | **94.84%** | **attacker (client 4) excluded**: score 42.14 vs threshold 10.58 |

Tier 1 ran per mini-batch step in every round (102–108 steps per client, max rank 63 against the 64 bound on both 128-wide layers, replay error ≤ 1.5e-6) and accepted every client, including the attacker, whose trace is re-derived for its poisoned weights and stays within the bound (see [`results/RESULTS.md`](results/RESULTS.md)). All five commits form an intact BMLP hash chain; the traceability audit verifies 94/94 guard-protection entries (36 guards, 56 storage writes, 2 ETH transfers) in the deployed, optimized `Verifier.sol` bytecode.

**Tier 3 gas** ([`results/gas_report.json`](results/gas_report.json), py-evm): `submitUpdateWithSnarkProof` 387,712 gas (≈ $29 on L1 / ≈ $0.14 on an L2, under the price assumptions in the file); `verifyParameterProof` 29,860–45,190 gas for depth 4–16; `slashClient` 39,786 gas.

**Compiler audit**: `scripts/mutation_test_judge.py` passes 6/6 (3 functions × optimizer OFF/ON with the legacy optimizer): honest contracts pass, and every gate-deleted mutant is caught.

---

## Quickstart

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

The Groth16 path needs Node.js plus the circom/snarkjs build described in [`fedverify/security/circuits/README.md`](fedverify/security/circuits/README.md).

### Interactive website (5-step guided demo)

```bash
python -m uvicorn backend.main:app --port 8000     # terminal 1
cd frontend && npm run dev                          # terminal 2 → http://localhost:5173
```

| Screen | What it shows live |
|---|---|
| 1 · Big Picture | Clickable pipeline map; replay of the recorded 5-round run; optional live re-run |
| 2 · Receipt Check | Tensor-SumCheck vs Groth16 on honest / forged / label-poisoned updates |
| 3 · Peer Filter | Self-masking demo, false-alarm comparison, live attack-vs-defense lab, full scorecard |
| 4 · Blockchain Judge | Deploy, stake, on-chain proof check, slash, lineage chain, single-weight Merkle audit, cost translator |
| 5 · Safety Inspector | Gate-dominance + mutation tests as a function × optimizer matrix |

Live re-runs from the website write to `checkpoints/api_pipeline_live/`, never over the recorded run.

### Proof of Sampling research mode

In **Big Picture → Watch a real 5-round run**, select **Use Proof of Sampling** and start a live run. The API accepts `{"proof_of_sampling": true}` at `POST /api/pipeline/run`. To run the same policy from the command line:

```bash
python -m fedverify.experiments.run_full_pipeline --proof-of-sampling
```

The CLI writes its traceability audit, model lineage, and per-round telemetry under `checkpoints/sampling_pipeline/`. Live jobs save their sampling transcript to `checkpoints/api_pipeline_live/<job_id>/proof_of_sampling.json`.

**Research basis.** Hyperbolic's PoSP samples independent recomputation of a deterministic task after the asserter submits its result. Its honest equilibrium depends on rewards, penalties, accurate arbitration, and assumptions about collusion. For FedVerify's private local training, the useful idea is the timing of the challenge. VeriML provides prior art for choosing random iterations in a committed training trace. FedVerify's extension uses each registered client's recent verification evidence to allocate the Tier 1 audit budget alongside DW-SVD. [PoSP, §§2–3](https://arxiv.org/html/2405.00295v3) · [VeriML](https://arxiv.org/abs/1909.06961)

1. Each client submits weights and a SHA-256 commitment to its gradient trace without generating proofs. After receiving the round's submissions, the coordinator draws a fresh nonce. Domain-separated HMAC-SHA-256 draws bind the audit and the sampled step indices to the round, client ID, and trace commitment.
2. The client generates Tensor-SumCheck proofs for the requested steps. The server checks tensor formats and the commitment across the full trace and replays the declared optimizer against the submitted trainable weights. It checks the rank bound at every step of every audit, whatever the client's history, and below two consecutive clean rounds requests proofs for up to four steps.
3. After two clean rounds, the reduced audit requests Tensor-SumCheck proofs at up to two steps; the rank scan still covers every step. A 25% independent chance per eligible submission restores the four-step proof budget. Rejected or missing updates and DW-SVD flags reset the clean streak. Each clean round requires at least one verified proof. When every submission fails Tier 1, the round keeps the previous global weights.
4. Updates that pass Tier 1 still flow through DW-SVD and weighted FedAvg. The existing lineage bridge commits the resulting model. Off-chain telemetry includes the nonce, commitment, chosen steps, audit mode, matrix rank and proof counts, timings, and evidence status.

**Coverage and cost.** Sampling only decides which steps carry Tensor-SumCheck proofs. The rank bound is checked at every step in every mode, so a trace with even one full-rank step is always rejected. (An earlier version also sampled the rank scan for eligible clients; with `k = 2` of `T ≈ 100` steps and the 25% full-scan draw, a single forged step was caught only about 26.5% of the time per round, and a sleeper attacker that behaves for two rounds earns exactly that weaker audit.) On long traces with the same number of proof-bearing layers per step, eligible updates average 2.5 requested proof steps versus four in the standard pipeline. The full trace still has to be transmitted, hashed, and replayed. Compare proof counts and timings, and detection outcomes across runs before making a latency or robustness claim.

An eligible client has passed the recorded checks and can still submit poisoned training or a rank-bounded forgery. The prototype trusts an in-process coordinator for fresh randomness and registered client identities. It implements no PoSP reward or arbitration game. Tensor-SumCheck exposes the gradient trace to the coordinator and provides structural evidence. The existing Groth16 circuit is zero-knowledge for its fixed 8→4→2 SGD statement. A live zero-knowledge audit would need a proof for the FEMNIST model and optimizer, with public inputs binding each sampled step to the round's committed trace.

**Sampled zero-knowledge demo.** In **Blockchain Judge → Sample Groth16 proofs**, the judge stores a hash of the four public signals for one GradientStep before drawing an audit on a fresh local EVM. The statement must start from the round's model commitment (`setRoundModelCommit`) and can be committed only once, so nobody can reuse a statement that is already proven; the demo shows a second client's copy being refused. Only selected submissions call the prover. The judge checks that the answered signals hash to the committed ones and verifies the proof against them. The 20% setting calls for one proof per five submissions in expectation. Measured gas: about 240k to commit, 35k to draw and 252k to answer, so about 326k per update at 20% against 391k for `submitUpdateWithSnarkProof` on every update (`python scripts/test_sampling_contract.py`). Use 0% and 100% to show each path on demand. The proof path needs the wasm and zkey from the [circuit setup](fedverify/security/circuits/README.md). The demo exports a matching Solidity verifier from the local zkey, which also works with a rebuilt setup. The draw uses a future block hash, which a real block producer can influence. This demo exercises the existing contract's proof flow without using pending audit records as approvals for model aggregation.

```bash
python -m pytest -q scripts/test_proof_of_sampling.py scripts/test_sampled_groth16.py
```

### Experiments

```bash
python run_all_experiments.py            # every step below, with a PASS/FAIL summary
make test                                # scripts/mutation_test_judge.py
python -m fedverify.experiments.run_full_pipeline          # 5-round end-to-end run (~4 min CPU)
python -m fedverify.experiments.run_sumcheck_benchmark     # Tier 1 benchmark
python -m fedverify.experiments.run_gas_benchmark          # Tier 3 gas
python -m fedverify.experiments.run_baseline_comparison    # 175-run Tier 2 grid (hours on CPU)
make results                                               # regenerate figures + results/RESULTS.md from the JSON
```

> Re-running the benchmarks overwrites `results/*.json`. Timings are machine-dependent, so numbers will drift from the paper's.

---

## Repository structure

```
backend/                  FastAPI service the website calls (routers: snark, fl, chain, pipeline, results, audit)
frontend/                 React + Vite website (src/pages: the 5 story screens + Benchmarks)
fedverify/
  core/                   FL engine: server, client, partitioner, attackers, adaptive_attackers
  security/               tensor_sumcheck.py (Tier 1), snark_prover.py + circuits/ (Groth16),
                          spectral_filter.py (Tier 2 DW-SVD), baseline_aggregators.py, zkp_prover.py
  contracts/              Verifier.sol / GradientStepVerifier.sol, onchain_bridge.py (py-evm),
                          parameter_merkle.py, blockchain_bridge.py (Python simulator)
  experiments/            all runnable experiments
scripts/                  gate_dominance.py, audit_gate.py, mutation_test_judge.py, generate_figures.py, generate_results_md.py
results/                  benchmark JSON, RESULTS.md, figures/
checkpoints/full_pipeline/  recorded 5-round run: run_telemetry.json, lineage.json, traceability_audit.json
paper/                    main.tex (figures come from results/figures/; compile from paper/ with pdflatex/latexmk)
presentation/             5-minute demo speaker script
```

---

## Known limitations

1. **Tier 2 runs off-chain.** The contract receives the spectral score as an argument; it does not re-verify the SVD/MAD computation. Each round now logs a SHA-256 certificate of the exact DW-SVD statistics (`tier2_certificate_sha256` in the run telemetry). Anyone holding the same updates can recompute and check the decision, but this narrows the trust gap rather than closing it.
2. **Tier 1 checks structure, not intent.** Per-step checking (`fedverify/security/step_trace.py`, tested by `scripts/test_step_trace.py`) makes the rank bound bind on the 128-wide layers (B = 64), so made-up full-rank edits are rejected. But a real poisoned SGD step, or a deliberately rank-≤64 forgery, still passes, and the 10×128 output layer can never exceed the bound (reported as `vacuous_layers`). BatchNorm running statistics aren't covered by gradients. The recorded 5-round run uses per-step checking; its attacker passes Tier 1 with exactly such a forgery and is caught by Tier 2 in round 5.
3. **DW-SVD vs subtle backdoors:** weak and high-variance (see table).
4. **Statistical/threat scope:** 5 seeds, f = 1 of 8, black-box attacks in the grid. Gray/white-box attacker classes exist in `adaptive_attackers.py` but are not in the table. No formal significance tests.
5. **Compiler audit scope:** the auditor proves *ordering*: every storage write and value-moving call is reachable only through a guard's non-reverting branch, on a context-sensitive CFG of the deployed (optimized) bytecode (`scripts/evm_paths.py`). It does not prove the guard is the *right* one or checks the *right* thing. `python scripts/traceability_caveats.py` shows each gap on a real mutant: with any guard present, deleting a specific check (C1) or `onlyAggregator` (C2) still passes the whole-contract audit, and so does a trivially true `require()` (C5). Mutants are hand-built, not historical compiler bugs, and the audit is not tied to a deployed code hash. `--via-ir` is **not yet supported**: under via-IR, solc maps every `JUMPI` to the whole-contract source range, so gate localization fails. (Before this CFG rewrite, internal-call returns were unresolved and unreachable blocks counted as dominated by every gate, so a `require()` moved after its write still passed, and an ungated ETH transfer produced no audit rows. Both are fixed and covered by tests.)
6. **Cost:** on-chain Groth16 verification is ≈ $29 per update on L1 under the stated assumptions; an L2 rollup is the practical target.

---

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017
- Blanchard et al., *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent*, NeurIPS 2017
- Cao et al., *FLTrust: Byzantine-robust Federated Learning via Trust Bootstrapping*, NDSS 2021
- Caldas et al., *LEAF: A Benchmark for Federated Settings*, arXiv:1812.01097
- Lund, Fortnow, Karloff & Nisan, *Algebraic Methods for Interactive Proof Systems*, JACM 1992
- Groth, *On the Size of Pairing-based Non-interactive Arguments*, EUROCRYPT 2016
- Tsankov et al., *Securify: Practical Security Analysis of Smart Contracts*, CCS 2018

Full bibliography: `paper/main.tex`.

## License

MIT — see [LICENSE](LICENSE).
