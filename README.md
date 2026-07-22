<div align="center">

# FedVerify — Zero-Trust Security for Decentralised AI

**A five-phase end-to-end security architecture for Federated Learning**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch)](https://pytorch.org)
[![Solidity](https://img.shields.io/badge/Solidity-0.8-363636?logo=solidity)](https://soliditylang.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Dataset: FEMNIST](https://img.shields.io/badge/Dataset-FEMNIST%20(LEAF)-orange)](https://arxiv.org/abs/1812.01097)

</div>

---

## The Problem

When hospitals, banks, or edge devices collaborate to train a shared AI model — **Federated Learning (FL)** — no participant ever shares their raw data. That privacy guarantee is valuable. But it creates a fundamental vulnerability: **the aggregation server cannot verify whether a client computed its gradient honestly.**

A single malicious participant can:
- **Poison the global model** by scaling their gradient 50× (model-replacement attack)
- **Flip targeted predictions** without touching anyone else's data
- **Leave no forensic trace** — standard FL has no audit trail

> *"The system is fundamentally broken."*

**FedVerify** is a prototype of what a complete, trustless FL system looks like: every gradient is cryptographically attested, every aggregation is defended by spectral anomaly detection, every model version is immutably committed, and the compiler path from source to deployed bytecode is audited.

---

## Architecture

```
  Federated Clients  ──────────────────────────────────────────────────────┐
  (hospitals/banks/                                                         |
   edge devices)                                                            v
                              ┌─────────────────────────────────────────────┐
                              │         FedVerify Security Pipeline         │
                              │                                             │
  Client update ──[Phase 3]──>│  ZKVerificationFilter                      │
  + ZK Proof                  │  SumCheckGKR (Fiat-Shamir)                  │
                              │  Reject forged proofs before aggregation    │
                              │                 |                           │
                              │                 v                           │
                              │  [Phase 2]  SpectralFilter                  │
                              │  SVD outlier detection                       │
                              │  Drop statistical anomalies                  │
                              │                 |                           │
                              │                 v                           │
                              │  [Phase 1]  Weighted FedAvg                 │
                              │  Aggregate surviving updates                 │
                              └───────────────┬─────────────────────────────┘
                                              │
                              [Phase 4] BMLP Commit ──> Merkle-chained ledger
                              [Phase 5] Traceability ──> AST → IR → EVM audit
```

---

## Five Phases

### Phase 1 — Model-Agnostic FL Harness
A clean federated learning loop that works with **any PyTorch model**. Swapping architectures (MLP → GraphSAGE → transformer) requires only implementing the `FederatedModel` interface.

**Dataset:** [FEMNIST](https://arxiv.org/abs/1812.01097) (LEAF benchmark, Caldas et al. 2018) — writer-partitioned EMNIST. Each client corresponds to a pool of 100 real handwriting writers, giving genuine (not synthetic) non-IID data distributions.

### Phase 2 — SVD Spectral Defence
Detects poisoning attacks by projecting client updates onto the top singular vector of the centred update matrix. Poisoned gradients are statistical outliers in this projection — they are filtered before aggregation.

**Threshold:** `median(scores) + k × MAD(scores)` (robust, not sensitive to outlier pollution).

### Phase 3 — SumCheckGKR Zero-Knowledge Proof
Each client proves their gradient was computed honestly via a non-interactive SumCheck protocol (Fiat-Shamir transform). The verifier runs in O(log D) time — independent of model size.

The proof binds the claimed computation to a specific weight transition (pre-training → post-training), preventing replay attacks across rounds.

### Phase 4 — Blockchain Model Lineage Protocol (BMLP)
After every aggregation round, the global model is committed as a Merkle-rooted, SHA-256 chained record — an immutable audit trail of every model version. Implemented as a Python simulation bridge (`blockchain_bridge.py`) that mirrors the `Verifier.sol` Solidity contract.

### Phase 5 — Dual-Layer Traceability Audit
Proves that the compiled `Verifier.sol` bytecode faithfully implements the source security intent. Maps each security-critical construct (every `require()`, `modifier`, state mutation, and event) through the full compilation chain:

```
Solidity source → AST node → LLVM IR → EVM opcode → bytecode offset
```

Each transition is cryptographically bound by SHA-256 hashes.

---

## Results

> Full results with all figures: [`results/RESULTS.md`](results/RESULTS.md)

### Convergence (FEMNIST, 5 rounds)

| Round | Test Accuracy | Merkle Root (prefix) |
|-------|-------------|---------------------|
| 1 | 93.26% | `dd3dfa98c254...` |
| 2 | 94.62% | `2d771217529f...` |
| 3 | 95.40% | `44a5ee1bfd10...` |
| 4 | 95.76% | `b6aa2f35ca15...` |
| **5** | **95.90%** | `8d9218ed7c3e...` |

### Security benchmark

| Scenario | Final Accuracy | Attack Success Rate |
|----------|---------------|-------------------|
| Baseline (no attack) | 97.18% | 0.78% |
| Undefended (label-flip, round 5) | **11.35%** | **100%** — model collapsed |
| **FedVerify** | **96.97%** | **0.68%** — attack neutralised |

### Pipeline validation

| Phase | Component | Status |
|-------|-----------|--------|
| 1 | Federated Learning on FEMNIST | ✅ 95.90% accuracy |
| 2 | SVD Spectral Filter | ✅ Malicious client dropped |
| 3 | SumCheckGKR ZKP | ✅ Forged proof rejected |
| 4 | BMLP chain | ✅ 5 commits, intact |
| 5 | Traceability (35/35) | ✅ All constructs verified |

---

## Repository Structure

```
verifiable-ai/
├── fedverify/                    # Core Python package
│   ├── core/                     # FL engine (server, client, partitioner, attackers)
│   ├── data/                     # Dataset loaders
│   │   └── femnist.py            # FEMNIST writer-partitioned loader (LEAF benchmark)
│   ├── models/                   # Model registry (MLP, GraphSAGE)
│   ├── security/                 # Defence layers
│   │   ├── spectral_filter.py    # Phase 2: SVD anomaly detection
│   │   ├── zkp_prover.py         # Phase 3: SumCheckGKR prover + verifier
│   │   └── traceability.py       # Phase 5: AST → IR → EVM audit
│   ├── contracts/                # Phase 4: on-chain simulation
│   │   ├── blockchain_bridge.py  # Python mirror of Verifier.sol
│   │   └── Verifier.sol          # Solidity Autonomous Judge contract
│   └── experiments/              # Runnable entry points
│       ├── run_full_pipeline.py  # Complete 5-phase experiment
│       ├── run_mlp.py            # Phase 1 only (MLP baseline)
│       ├── run_mlp_phase2.py     # Phase 1–2 (+ spectral)
│       └── run_graphsage.py      # GraphSAGE variant
├── contracts/
│   └── Verifier.sol              # Canonical Solidity contract source
├── scripts/
│   ├── gate_dominance.py         # CFG dominance analyser for EVM bytecode
│   ├── traceability.py           # Standalone traceability CLI
│   └── compile_to_combined.js    # Compile Verifier.sol to combined-json
├── results/
│   ├── RESULTS.md                # Full experimental results
│   └── figures/                  # All 6 result plots (PNG)
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

> **PyTorch**: The `requirements.txt` pins CPU PyTorch. For GPU support, install from https://pytorch.org/get-started/locally/ first.

### 2. Run the complete 5-phase pipeline

```bash
python -m fedverify.experiments.run_full_pipeline
```

This will:
- Download FEMNIST (EMNIST-digits, ~562MB, once only)
- Partition data into 5 writer-based non-IID clients
- Run 5 FL rounds with 1 malicious client (client 4, label-flip ×50)
- Apply ZKP verification → spectral filtering → FedAvg each round
- Commit each round's model to the BMLP chain
- Audit `Verifier.sol` traceability

Expected runtime: **~4 minutes on CPU**.

### 3. Run only the traceability audit

```bash
python scripts/traceability.py contracts/Verifier.sol
```

### 4. Individual experiments

```bash
# Phase 1 only (plain FedAvg, no defence)
python -m fedverify.experiments.run_mlp

# Phases 1–2 (spectral filter added)
python -m fedverify.experiments.run_mlp_phase2
```

---

## Research Limitations (Honesty Gaps)

This is a research prototype. The following are known and deliberately documented:

| Layer | Limitation |
|-------|-----------|
| **ZKP (Phase 3)** | `zkp_prover.py` implements the correct SumCheck + Fiat-Shamir mathematical structure but is not a production cryptographic library. Proofs are floating-point, not field-arithmetic. The claim is architectural. |
| **Spectral Filter (Phase 2)** | Formal false-positive rates on real non-IID (FEMNIST) have not been established. Honest but heterogeneous clients (writers with unusual digit distributions) can be flagged. |
| **zkEVM** | The traceability auditor is validated against standard EVM `solc` output. Compilation to zkEVM (`zksolc`) is architecturally identical but not empirically tested. Noted as future work. |
| **Threat model** | Evaluated against a 50× gradient-scaling label-flip attack. Adaptive attacks (gradient clipping evasion, norm-bounded poisoning) are not tested. |
| **Blockchain** | `BlockchainBridge` simulates on-chain behaviour in Python. Production deployment via Web3.py to a live EVM chain is not included. |

---

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017 (FedAvg)
- Blanchard et al., *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent*, NeurIPS 2017
- Caldas et al., *LEAF: A Benchmark for Federated Settings*, arXiv:1812.01097, 2018
- Lund & Fortnow, *Algebraic Methods for Interactive Proof Systems*, JACM 1992 (SumCheck)
- Ethereum Yellow Paper, Appendix H (EVM opcodes)
- Jiang et al., *Semantic Gaps in Solidity Smart Contracts*, 2018

---

## License

MIT — see [LICENSE](LICENSE).
