# FedVerify — Zero-Trust Security for Decentralized AI (Federated Learning)

FedVerify is an end-to-end security architecture for decentralized AI (federated learning). It defends both the math (algorithmic integrity) and the code (infrastructural integrity) through a multi-phase pipeline:

- Phase 1: Model-agnostic Federated Learning harness (MLP on MNIST, GraphSAGE supported)
- Phase 2: Spectral-driven outlier estimation (SVD-based filter) — `fedverify/security/spectral_filter.py`
- Phase 3: Secure Gradient Validation Circuit (SumCheckGKR) — `fedverify/security/zkp_prover.py`
- Phase 4: Autonomous on-chain Judge & BMLP (Solidity + Python bridge) — `fedverify/contracts/Verifier.sol`, `fedverify/contracts/blockchain_bridge.py`
- Phase 5: Dual-layer Traceability Protocol (AST → IR → EVM mapping) — `fedverify/security/traceability.py`

This repository contains a prototype that simulates the full stack locally (no blockchain node required).

## Quickstart

1. Create a Python environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Install PyTorch and PyG per your system & CUDA version (see comments in requirements.txt)
```

2. Run the full pipeline (CPU/GPU auto-detected):

```powershell
python -m fedverify.experiments.run_full_pipeline
```

3. Run only the traceability audit (quick):

```powershell
python -c "from fedverify.experiments.run_full_pipeline import run_traceability_audit; run_traceability_audit()"
```

## Frontend Dashboard

A lightweight dashboard is provided under `fedverify/frontend`.

Run it with:

```powershell
cd fedverify
python -m fedverify.frontend.app
# then open http://127.0.0.1:5000 in your browser
```

## Notes

- The prototype uses a Python `BlockchainBridge` to simulate on-chain behavior; replacing it with Web3 calls to a real chain is straightforward.
- SumCheckGKR is simulated for the prototype; in production you'd replace this with a vetted ZK library.
- Traceability auditor is a high-fidelity simulator: it produces an audit table linking source constructs to EVM opcode mappings.

## Contributing

Feel free to open issues or submit PRs. If you want me to run the full pipeline here and capture logs, or extend the dashboard (visualizations, auth, Web3 integration), tell me which feature to prioritize.

## License

MIT
