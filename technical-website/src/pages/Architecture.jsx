import { NextStep, PageHeader, Section } from '../components/story'
import { Tag } from '../components/ui'

const TECH_STACK = [
  {
    layer: 'Federated ML Engine',
    tech: 'PyTorch 2.x · NumPy · TorchVision · PyTorch Geometric + OGB',
    role: 'Trains client models locally (784→128→10 MLP on FEMNIST/MNIST and GraphSAGE on ogbn-arxiv) and computes FedAvg updates.',
    why: 'FederatedServer treats model weights as an opaque state dict, keeping Tier 1–3 defenses model-agnostic.',
  },
  {
    layer: 'Tier 1 Fast Receipt',
    tech: 'Tensor-SumCheck (Python/NumPy) · Fiat–Shamir',
    role: 'Proves in ~2.9 ms (8→4→2) or 2.40 s (1M params) that the weight update has rank ≤ declared batch size without a trusted setup.',
    why: 'Eliminates the multi-second per-update overhead of full zk-SNARK circuits for routine verification.',
  },
  {
    layer: 'Tier 1 Deep Escalation',
    tech: 'Circom 2.2 · snarkjs (Groth16) · Poseidon Commitments',
    role: 'Proves exact quantized fixed-point SGD arithmetic over 91,074 R1CS constraints with zero-knowledge privacy.',
    why: 'snarkjs PLONK setup timed out (>3 hrs) at 91k constraints, whereas Groth16 setup completed in 23.6 s and exports directly to Solidity.',
  },
  {
    layer: 'Tier 2 Peer Filter',
    tech: 'DW-SVD · Median / MAD · Baseline Aggregators',
    role: 'Projects updates onto top singular vectors, applies distribution whitening for non-IID data, and computes a SHA-256 round certificate.',
    why: 'Avoids mean/std self-masking while benchmarking transparently against Standard SVD, Krum, Trimmed Mean, Bulyan, CosDefense, and FLTrust.',
  },
  {
    layer: 'Tier 3 On-Chain Judge',
    tech: 'Solidity 0.8 · web3.py · eth-tester · py-evm',
    role: 'Executes real EVM transactions for staking, slashing, on-chain Groth16 pairing checks, BMLP commit chaining, and Merkle parameter proofs.',
    why: 'Produces real gas accounting and EVM revert semantics in-process without needing an external testnet node.',
  },
  {
    layer: 'Compiler Safety Inspector',
    tech: 'solc 0.8.36 · CFG Dominator Trees · Mutation Suite',
    role: 'Disassembles compiled EVM bytecode (optimizer OFF/ON) and verifies every SSTORE is dominated by its required JUMPI gate.',
    why: 'Catches compiler-level discrepancies that source-only Solidity reviews cannot observe.',
  },
  {
    layer: 'Web Service & UI',
    tech: 'FastAPI · Uvicorn · React 19 · Vite 8 · Recharts · Tailwind CSS',
    role: 'Exposes background job polling and live RPC endpoints for training, proofs, EVM calls, and mutation tests.',
    why: 'Keeps long-running PyTorch and solc jobs responsive via incremental polling while reading saved JSON artifacts verbatim.',
  },
]

const MODULE_MAP = [
  { dir: 'fedverify/core/', desc: 'FederatedServer, FederatedClient, DataPartitioner (Dirichlet & writer splits), MaliciousClient, AdaptiveNormMaliciousClient.' },
  { dir: 'fedverify/security/', desc: 'tensor_sumcheck.py, snark_prover.py, witness_builder.py, spectral_filter.py (DW-SVD), baseline_aggregators.py, circuits/*.circom.' },
  { dir: 'fedverify/contracts/', desc: 'Verifier.sol (FedVerifyJudge), GradientStepVerifier.sol, onchain_bridge.py (py-evm), parameter_merkle.py, blockchain_bridge.py.' },
  { dir: 'scripts/', desc: 'gate_dominance.py, audit_gate.py, mutation_test_judge.py, generate_figures.py, generate_results_md.py.' },
  { dir: 'backend/routers/', desc: 'FastAPI routers: snark.py, fl.py, chain.py, pipeline.py, results.py, audit.py.' },
  { dir: 'results/ & checkpoints/', desc: 'Committed benchmark JSON (sumcheck_benchmark.json, baseline_comparison_results.json, gas_report.json) and 5-round run telemetry.' },
]

const API_ENDPOINTS = [
  { method: 'GET', path: '/api/results/paper-summary', purpose: 'Serves committed JSON results, gas report, 5-round telemetry, and BMLP lineage.' },
  { method: 'POST', path: '/api/snark/compare', purpose: 'Runs Tensor-SumCheck (64×32 layer) and optionally Groth16 (8→4→2) on honest/forged/poisoned scenarios.' },
  { method: 'POST', path: '/api/fl/run', purpose: 'Launches an async multi-round MNIST training job with selectable attack and aggregator.' },
  { method: 'POST', path: '/api/pipeline/run', purpose: 'Re-runs the 5-round FEMNIST pipeline into checkpoints/api_pipeline_live/.' },
  { method: 'POST', path: '/api/chain/*', purpose: 'Deploys contracts to py-evm, stakes deposits, verifies Groth16/Merkle proofs, commits models, slashes.' },
  { method: 'POST', path: '/api/audit/run-mutation-tests', purpose: 'Executes scripts/mutation_test_judge.py across 3 functions × optimizer OFF/ON.' },
]

export default function Architecture() {
  return (
    <div className="space-y-16 pb-16">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-12 space-y-12">
        <PageHeader
          eyebrow="Technical Architecture"
          title="Implementation stack, modules, and API surface"
          tech="Python 3.11+ · PyTorch · Circom/snarkjs · Solidity 0.8 / py-evm · FastAPI · React 19"
        >
          Intended for technical evaluators and faculty reviewing how the system is engineered, why specific cryptographic and EVM tools were
          selected, and where each piece lives in the repository.
        </PageHeader>

        <Section title="Technology choices and their exact roles" subtitle="Every library in the project serves a concrete verification or execution boundary.">
          <div className="border border-[#C2B69A] rounded-md overflow-hidden bg-[#F7F4EC]">
            <table className="w-full text-sm text-left border-collapse">
              <thead>
                <tr className="bg-[#E9DFC9] border-b border-[#C2B69A] text-xs uppercase tracking-wider text-[#292F2A]">
                  <th className="px-4 py-3 font-semibold">Layer</th>
                  <th className="px-4 py-3 font-semibold">Technologies</th>
                  <th className="px-4 py-3 font-semibold">Role in FedVerify</th>
                  <th className="px-4 py-3 font-semibold">Design Rationale</th>
                </tr>
              </thead>
              <tbody>
                {TECH_STACK.map((row) => (
                  <tr key={row.layer} className="border-b border-[#D9D0BA] last:border-b-0 align-top">
                    <td className="px-4 py-3.5 font-semibold text-[#244C3B] whitespace-nowrap">{row.layer}</td>
                    <td className="px-4 py-3.5 mono text-xs text-[#292F2A]">{row.tech}</td>
                    <td className="px-4 py-3.5 text-[#292F2A] leading-relaxed">{row.role}</td>
                    <td className="px-4 py-3.5 text-[#5A625B] leading-relaxed">{row.why}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>

        {/* Repository & API map */}
        <div className="grid lg:grid-cols-2 gap-8">
          <Section title="Repository structure" subtitle="Where the verification logic and experiments live.">
            <div className="border border-[#C2B69A] rounded-md divide-y divide-[#D9D0BA] bg-[#EFE8D6]/40">
              {MODULE_MAP.map((m) => (
                <div key={m.dir} className="px-4 py-3.5 space-y-1">
                  <div className="mono text-xs font-semibold text-[#244C3B]">{m.dir}</div>
                  <div className="text-sm text-[#292F2A] leading-relaxed">{m.desc}</div>
                </div>
              ))}
            </div>
          </Section>

          <Section title="Live FastAPI endpoints" subtitle="REST routes driving the interactive demonstrations.">
            <div className="border border-[#C2B69A] rounded-md divide-y divide-[#D9D0BA] bg-[#EFE8D6]/40">
              {API_ENDPOINTS.map((ep) => (
                <div key={ep.path} className="px-4 py-3.5 space-y-1">
                  <div className="flex items-center gap-2">
                    <Tag tone={ep.method === 'GET' ? 'forest' : 'terracotta'}>{ep.method}</Tag>
                    <span className="mono text-xs font-semibold text-[#292F2A]">{ep.path}</span>
                  </div>
                  <div className="text-sm text-[#5A625B] leading-relaxed">{ep.purpose}</div>
                </div>
              ))}
            </div>
          </Section>
        </div>
      </div>

      {/* Deep Charcoal Technical Specification Band */}
      <section className="bg-[#292F2A] text-[#F7F4EC] border-y border-[#1B201C]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-14 space-y-6">
          <div className="space-y-1">
            <div className="text-xs font-semibold uppercase tracking-[0.08em] text-[#B69A59]">Core Cryptographic & Contract Invariants</div>
            <h2 className="text-2xl font-bold text-[#F7F4EC]">What the backend enforces at runtime</h2>
          </div>

          <div className="grid md:grid-cols-2 gap-6 text-xs mono">
            <div className="border border-white/15 bg-black/25 rounded p-5 space-y-2">
              <div className="text-[#B69A59] font-semibold uppercase tracking-wider">Tier 1 · Rank-Bounded SumCheck</div>
              <pre className="whitespace-pre-wrap text-[#E9DFC9] leading-relaxed">
{`// backend/routers/snark.py (_run_fast_check)
proof = prover.prove(W_before, W_after, lr=lr, claimed_batch_size=B)
observed_rank = effective_rank((W_before - W_after) / lr)
// Real SGD step over B samples satisfies rank <= B.
// Forged noise update produces rank 32 > B=4 -> REJECTED.`}
              </pre>
            </div>
            <div className="border border-white/15 bg-black/25 rounded p-5 space-y-2">
              <div className="text-[#B69A59] font-semibold uppercase tracking-wider">Tier 3 & Audit · Guard Dominance</div>
              <pre className="whitespace-pre-wrap text-[#E9DFC9] leading-relaxed">
{`// scripts/mutation_test_judge.py targets on Verifier.sol
1. submitUpdate  -> inline require(verifyProof(...)) dominates SSTORE
2. commitModel   -> onlyAggregator require() dominates modelLineage.push
3. slashClient   -> onlyAggregator require() dominates isSlashed = true
// Tested under solc legacy optimizer OFF & ON (6/6 matrix).`}
              </pre>
            </div>
          </div>
        </div>
      </section>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="grid md:grid-cols-2 gap-4">
          <NextStep to="/demos" label="Try the Live Backend Labs">
            Exercise these exact endpoints interactively in the browser.
          </NextStep>
          <NextStep to="/benchmarks" label="Review Full Benchmarks & Limitations">
            Inspect the 175-run grid, gas tables, and honest project boundaries.
          </NextStep>
        </div>
      </div>
    </div>
  )
}
