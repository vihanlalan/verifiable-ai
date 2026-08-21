import { Link } from 'react-router-dom'
import { Card, Badge } from '../components/ui'

const PHASES = [
  {
    id: 1,
    title: 'Groth16 SNARK Circuit',
    desc: 'circom + snarkjs prove a gradient-descent step was computed correctly over Poseidon-committed weights and a Merkle-committed batch. 91,074 R1CS constraints, real field arithmetic.',
    status: 'Real & verified',
    to: '/snark',
    facts: ['~4.2s witness gen', '~3.1s proof gen', '<0.5s verify'],
  },
  {
    id: 2,
    title: 'FL Security Layer',
    desc: 'SVD/MAD spectral outlier detection plus Krum, Trimmed-Mean, and Bulyan Byzantine-robust aggregators, tested against label-flip and norm-bounded/adaptive poisoning attacks.',
    status: 'Real & verified',
    to: '/fl',
    facts: ['5 aggregators', '4 attack types', 'live per-round training'],
  },
  {
    id: 3,
    title: 'Contract Traceability & Mutation Testing',
    desc: 'Dominator-tree gate analysis over compiled EVM bytecode, verified by mutation testing against the real FedVerifyJudge contract — not a stale draft.',
    status: 'Real & verified',
    to: '/audit',
    facts: ['3 security-critical functions', 'gate-dominance CFG analysis'],
  },
  {
    id: 4,
    title: 'On-Chain Deployment',
    desc: 'Real web3.py + py-evm transactions: deploy, register, submit updates, commit BMLP model lineage, slash, and gate submissions on a real Groth16 pairing-check transaction.',
    status: 'Real & verified',
    to: '/chain',
    facts: ['Real gas accounting', 'Real EVM execution'],
  },
]

export default function Overview() {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">FedVerify — Verifiable AI Console</h1>
        <p className="text-slate-400 mt-2 max-w-3xl">
          A live control surface over four real subsystems: a zk-SNARK that proves federated
          gradient-descent steps were computed correctly, Byzantine-robust FL defenses, a
          mutation-tested Solidity security auditor, and an on-chain judge contract that gates
          submissions on a real pairing-check transaction. Every action in this console triggers
          the actual backend code path — nothing here is mocked or pre-recorded.
        </p>
        <div className="mt-4 flex flex-wrap gap-3">
          <Link
            to="/pipeline"
            className="inline-flex items-center rounded-lg bg-indigo-500 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-400"
          >
            Run full pipeline demo
          </Link>
          <Link
            to="/pipeline"
            className="inline-flex items-center rounded-lg bg-slate-800 px-4 py-2 text-sm font-medium text-slate-200 transition-colors hover:bg-slate-700"
          >
            See what runs
          </Link>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {PHASES.map((p) => (
          <Link key={p.id} to={p.to} className="block group">
            <Card className="h-full transition-colors group-hover:border-indigo-500/50">
              <div className="flex items-start justify-between mb-2">
                <div className="text-xs text-slate-500 font-medium">PHASE {p.id}</div>
                <Badge tone="success">{p.status}</Badge>
              </div>
              <h3 className="text-base font-semibold text-slate-100 mb-2">{p.title}</h3>
              <p className="text-sm text-slate-400 leading-relaxed mb-3">{p.desc}</p>
              <div className="flex flex-wrap gap-1.5">
                {p.facts.map((f) => (
                  <Badge key={f} tone="neutral">{f}</Badge>
                ))}
              </div>
            </Card>
          </Link>
        ))}
      </div>

      <Card title="Known scope / honest limitations" subtitle="What this system does and doesn't guarantee">
        <ul className="text-sm text-slate-400 space-y-2 list-disc list-inside">
          <li>The SNARK proves <em>computation correctness</em>, not data truthfulness — it cannot detect a client who honestly trains on poisoned local data.</li>
          <li>An adaptive/norm-bounded attacker currently evades the spectral filter entirely (0/8 rounds flagged in evaluation) — there is no cryptographic backstop for this yet.</li>
          <li>The spectral score passed into <span className="mono">submitUpdateWithSnarkProof</span> is a plain argument, not computed or verified on-chain — a dishonest submitter could pass an arbitrary score alongside a valid proof.</li>
          <li>All FL experiments run at prototype scale (≤20 clients, ≤8 rounds) — the FL Defense Lab lets you run new ones interactively, but treat absolute numbers as illustrative, not production benchmarks.</li>
        </ul>
      </Card>
    </div>
  )
}
