# fedverify — General Federated Verifiable AI Security Framework

A model-agnostic security pipeline for federated learning.
Protects against algorithmic attacks (poisoning, evasion) and
infrastructural attacks (smart contract exploits) simultaneously.

---

## Project Phases

| Phase | Component                        | Status      |
|-------|----------------------------------|-------------|
| 1     | Model-agnostic federated harness | ✓ Complete  |
| 2     | SVD spectral defense             | ✓ Complete  |
| 3     | ZK proof layer (SumCheckGKR)     | ✓ Complete  |
| 4     | On-chain enforcement + BMLP      | ✓ Complete  |
| 5     | Compiler traceability protocol   | ✓ Complete  |

---

## Package Structure

```
fedverify/
    core/
        model_registry.py   # FederatedModel interface — the core abstraction
        client.py           # FederatedClient — model-agnostic local training + ZKP
        server.py           # FederatedServer — aggregation with pluggable pipeline
        partitioner.py      # DataPartitioner — Dirichlet non-IID splitting
        attackers.py        # MaliciousClient — label-flip poisoning + forged ZKP
    security/
        spectral_filter.py  # SVD spectral defense — Phase 2 middleware
        zkp_prover.py       # SumCheckGKR ZK proofs — Phase 3 middleware
        traceability.py     # Dual-layer traceability — Phase 5 audit
    contracts/
        Verifier.sol        # Autonomous on-chain judge — Phase 4
        blockchain_bridge.py# Python simulation of the smart contract
    models/
        graphsage.py        # GraphSAGE on ogbn-arxiv (test case 1)
        mlp.py              # MLP on MNIST (test case 2)
    experiments/
        run_graphsage.py    # Phase 1 validation (GraphSAGE)
        run_mlp.py          # Phase 1 validation (MLP)
        run_mlp_phase2.py   # Phase 2 three-scenario validation
        run_full_pipeline.py# Phases 3-5 end-to-end validation
```

---

## Phase 1 Validation

Phase 1 is complete when both experiments run through the
same harness without modification.

```bash
# Experiment 1 — GraphSAGE on ogbn-arxiv
python -m fedverify.experiments.run_graphsage

# Experiment 2 — MLP on MNIST (same harness, different model)
python -m fedverify.experiments.run_mlp
```

Expected results:
- GraphSAGE test accuracy: ~0.68-0.72 (leaderboard baseline: 0.7150)
- MLP test accuracy: ~0.95-0.97 (centralized baseline: ~0.98)

---

## Phase 2 Validation

Phase 2 demonstrates the full attack → defense pipeline:

```bash
# Three-scenario comparison (baseline / attack / defense)
python -m fedverify.experiments.run_mlp_phase2
```

Expected results:
- Scenario A (baseline): ~97% accuracy
- Scenario B (attack, no defense): significant accuracy degradation
- Scenario C (attack + spectral filter): ~97% accuracy restored, attacker flagged

---

## Phase 3-5 Validation

Full security pipeline demonstrating all five layers:

```bash
# End-to-end pipeline (ZKP + spectral + BMLP + traceability)
python -m fedverify.experiments.run_full_pipeline
```

Expected results:
- Malicious client ZK-proof: REJECTED by SumCheckGKR verifier
- Honest client ZK-proofs: VERIFIED
- Spectral filter: catches any remaining anomalous updates
- BMLP: immutable model lineage recorded with hash-chained commits
- Traceability: all security constructs in Verifier.sol traced source → bytecode

---

## Adding a New Model

Subclass FederatedModel and implement two methods:

```python
from fedverify.core import FederatedModel

class MyCNNModel(FederatedModel):
    def __init__(self, ...):
        net = MyCNNArchitecture(...)
        super().__init__(net, device)

    def train_round(self, dataloader, epochs, lr):
        # your training logic
        return self.model.cpu().state_dict()

    def evaluate(self, dataloader):
        # your evaluation logic
        return {"accuracy": ..., "loss": ...}
```

Plug it into FederatedClient and FederatedServer exactly as
in run_graphsage.py or run_mlp.py. No other changes required.

---

## Security Pipeline Architecture

The aggregation pipeline is composable middleware:

```python
from fedverify.security import SpectralFilter, ZKVerificationFilter
from fedverify.core.server import weighted_fedavg

# Layer 1: SpectralFilter wraps FedAvg
spectral_fn = SpectralFilter(
    base_aggregation_fn = weighted_fedavg,
    sensitivity         = 2.0,
)

# Layer 2: ZKVerifier wraps SpectralFilter
zk_filter = ZKVerificationFilter(
    base_aggregation_fn = spectral_fn,
)

# Inject into server — one-line change
server = FederatedServer(
    global_model    = global_model,
    clients         = clients,
    eval_dataloader = eval_loader,
    aggregation_fn  = zk_filter,  # Full security stack
)
```

The server itself never changes. Security is injected, not embedded.