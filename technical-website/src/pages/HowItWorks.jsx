import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRightIcon } from '../components/Icons'
import { NextStep, PageHeader, Section } from '../components/story'
import { DisclosurePanel, Tag } from '../components/ui'

const WALKTHROUGH = [
  {
    n: '01',
    name: 'Partner Registration & Stake',
    actor: 'Participant → FedVerifyJudge.sol',
    plain: 'Before joining training, each organization locks a refundable ETH deposit with the smart contract.',
    inputs: 'Account address + minimum 0.1 ETH stake',
    outputs: 'Active client flag recorded on EVM',
    tech: 'OnChainBridge.register_client() calls FedVerifyJudge.registerClient() on py-evm.',
    demo: '/blockchain-judge',
  },
  {
    n: '02',
    name: 'Private Local Training',
    actor: 'FederatedClient.train()',
    plain: 'Each hospital trains locally on its private records for E epochs on its batch and computes a weight update ΔW = W_after − W_before.',
    inputs: 'Global weights W_t + local private dataset',
    outputs: 'Updated weights W_client + declared batch count',
    tech: 'PyTorch MLPModel (784→128→10 on FEMNIST/MNIST) or GraphSAGE (ogbn-arxiv). Raw data never leaves the client.',
    demo: '/demos/pipeline',
  },
  {
    n: '03',
    name: 'Tier 1: Algebraic Receipt Check',
    actor: 'TensorSumCheckProver / SnarkProver',
    plain: 'The client attaches a fast proof showing the update’s rank does not exceed its declared sample count. Suspicious claims escalate to Groth16.',
    inputs: 'W_before, W_after, lr, declared batch size B',
    outputs: 'Pass/Reject verdict + optional Groth16 proof (π_a, π_b, π_c, public signals)',
    tech: 'ZKVerificationFilter checks Tensor-SumCheck (~2.9 ms on 8→4→2) or Groth16 over 91,074 R1CS constraints + Poseidon commitments.',
    demo: '/receipt-check',
  },
  {
    n: '04',
    name: 'Tier 2: Distribution-Whitened Peer Filter',
    actor: 'SpectralFilter (DW-SVD)',
    plain: 'Updates that pass Tier 1 are compared against one another. Outliers beyond the median/MAD cut-off are dropped before averaging.',
    inputs: 'Surviving client updates + heterogeneity whitening statistics',
    outputs: 'Filtered update set + per-client scores + SHA-256 round certificate',
    tech: 'SpectralFilter.__call__() whitens updates, computes top singular projection, evaluates Median/MAD threshold, and aggregates via weighted_fedavg.',
    demo: '/peer-filter',
  },
  {
    n: '05',
    name: 'Tier 3: On-Chain Commit, Dispute & Slashing',
    actor: 'FedVerifyJudge + BMLP + ParameterMerkle',
    plain: 'The new global model root is hash-chained onto the ledger, and any partner caught cheating can have its deposit confiscated.',
    inputs: 'Global weight Merkle root, accuracy, optional SNARK calldata, parameter proof',
    outputs: 'Immutable BMLP commit hash + client active/slashed state',
    tech: 'commitModel() appends to modelLineage[]; verifyParameterProof() verifies single-weight Merkle branches; slashClient() confiscates stake.',
    demo: '/blockchain-judge',
  },
  {
    n: '06',
    name: 'Offline Compiler Gate-Dominance Audit',
    actor: 'audit_gate.py + gate_dominance.py',
    plain: 'Before deployment, the inspector verifies the compiled contract bytecode still guards every storage write with its require() checks.',
    inputs: 'Verifier.sol compiled with solc (optimizer OFF & ON)',
    outputs: 'Dominator-tree proof (51/51 entries) + 6/6 mutation test pass',
    tech: 'Disassembles EVM bytecode into basic blocks, builds CFG dominators, confirms every SSTORE is dominated by its gate JUMPI.',
    demo: '/safety-audit',
  },
]

export default function HowItWorks() {
  const [active, setActive] = useState(0)
  const step = WALKTHROUGH[active]

  return (
    <div className="space-y-14 pb-16">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-12 space-y-12">
        <PageHeader
          eyebrow="System Walkthrough"
          title="How one training round moves through FedVerify"
          tech="Client Update → Tier 1 (SumCheck/Groth16) → Tier 2 (DW-SVD) → Weighted FedAvg → Tier 3 (EVM + BMLP)"
        >
          Follow the exact data flow implemented in the repository—from private training on client devices to on-chain model commits and
          bytecode safety checks.
        </PageHeader>

        {/* System Architecture SVG grounded in actual modules */}
        <Section
          title="End-to-end data flow"
          subtitle="Simple overview above; click any step in the interactive walkthrough below to inspect exact inputs, outputs, and module calls."
        >
          <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-4 sm:p-6 overflow-x-auto">
            <svg
              viewBox="0 0 920 260"
              className="w-full min-w-[680px]"
              role="img"
              aria-label="FedVerify end-to-end architecture diagram showing local training, Tier 1 Tensor-SumCheck and Groth16, Tier 2 DW-SVD filter, Weighted FedAvg, Tier 3 FedVerifyJudge and BMLP, and offline compiler audit"
            >
              <defs>
                <marker id="fv-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M0,1 L9,5 L0,9 z" fill="#244C3B" />
                </marker>
                <marker id="fv-arrow-terracotta" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M0,1 L9,5 L0,9 z" fill="#BD684B" />
                </marker>
              </defs>

              {/* Node 1: Local clients */}
              <rect x="16" y="36" width="150" height="84" rx="6" fill="#F7F4EC" stroke="#244C3B" strokeWidth="1.8" />
              <text x="91" y="64" textAnchor="middle" fill="#292F2A" fontSize="13" fontWeight="700">1. Clients Train</text>
              <text x="91" y="83" textAnchor="middle" fill="#5A625B" fontSize="11">Private local data</text>
              <text x="91" y="101" textAnchor="middle" fill="#244C3B" fontSize="10" fontFamily="monospace">FederatedClient</text>

              {/* Arrow 1->2 */}
              <line x1="166" y1="78" x2="206" y2="78" stroke="#244C3B" strokeWidth="1.8" markerEnd="url(#fv-arrow)" />

              {/* Node 2: Tier 1 */}
              <rect x="212" y="36" width="165" height="84" rx="6" fill="#F7F4EC" stroke="#244C3B" strokeWidth="1.8" />
              <text x="294" y="62" textAnchor="middle" fill="#292F2A" fontSize="13" fontWeight="700">2. Tier 1: Receipt</text>
              <text x="294" y="81" textAnchor="middle" fill="#5A625B" fontSize="11">Tensor-SumCheck (~2.9 ms)</text>
              <text x="294" y="99" textAnchor="middle" fill="#244C3B" fontSize="10" fontFamily="monospace">rank ≤ batch size</text>

              {/* Escalation branch */}
              <rect x="212" y="168" width="165" height="66" rx="6" fill="#292F2A" stroke="#B69A59" strokeWidth="1.5" />
              <text x="294" y="194" textAnchor="middle" fill="#F7F4EC" fontSize="12" fontWeight="600">Groth16 Escalation</text>
              <text x="294" y="213" textAnchor="middle" fill="#E9DFC9" fontSize="10" fontFamily="monospace">91,074 constraints</text>
              <line x1="294" y1="120" x2="294" y2="162" stroke="#BD684B" strokeWidth="1.6" strokeDasharray="4 3" markerEnd="url(#fv-arrow-terracotta)" />
              <text x="304" y="146" fill="#BD684B" fontSize="10" fontWeight="600">if suspicious</text>

              {/* Arrow 2->3 */}
              <line x1="377" y1="78" x2="417" y2="78" stroke="#244C3B" strokeWidth="1.8" markerEnd="url(#fv-arrow)" />

              {/* Node 3: Tier 2 */}
              <rect x="423" y="36" width="165" height="84" rx="6" fill="#F7F4EC" stroke="#244C3B" strokeWidth="1.8" />
              <text x="505" y="62" textAnchor="middle" fill="#292F2A" fontSize="13" fontWeight="700">3. Tier 2: Peer Filter</text>
              <text x="505" y="81" textAnchor="middle" fill="#5A625B" fontSize="11">DW-SVD · Median/MAD</text>
              <text x="505" y="99" textAnchor="middle" fill="#244C3B" fontSize="10" fontFamily="monospace">drops outliers → FedAvg</text>

              {/* Tier 2 note */}
              <rect x="423" y="168" width="165" height="66" rx="6" fill="#EFE8D6" stroke="#C2B69A" strokeWidth="1.5" />
              <text x="505" y="194" textAnchor="middle" fill="#292F2A" fontSize="12" fontWeight="600">Round Certificate</text>
              <text x="505" y="213" textAnchor="middle" fill="#5A625B" fontSize="10" fontFamily="monospace">tier2_certificate_sha256</text>
              <line x1="505" y1="120" x2="505" y2="162" stroke="#244C3B" strokeWidth="1.5" markerEnd="url(#fv-arrow)" />

              {/* Arrow 3->4 */}
              <line x1="588" y1="78" x2="628" y2="78" stroke="#244C3B" strokeWidth="1.8" markerEnd="url(#fv-arrow)" />

              {/* Node 4: Tier 3 */}
              <rect x="634" y="36" width="268" height="84" rx="6" fill="#244C3B" stroke="#244C3B" strokeWidth="1.8" />
              <text x="768" y="62" textAnchor="middle" fill="#F7F4EC" fontSize="13" fontWeight="700">4. Tier 3: FedVerifyJudge (EVM)</text>
              <text x="768" y="81" textAnchor="middle" fill="#E9DFC9" fontSize="11">Stake · Slash · On-chain SNARK · BMLP</text>
              <text x="768" y="99" textAnchor="middle" fill="#B69A59" fontSize="10" fontFamily="monospace">commitModel() / verifyParameterProof()</text>

              {/* Node 5: Compiler Audit */}
              <rect x="634" y="168" width="268" height="66" rx="6" fill="#F7F4EC" stroke="#BD684B" strokeWidth="1.8" />
              <text x="768" y="194" textAnchor="middle" fill="#292F2A" fontSize="12" fontWeight="700">5. Offline Bytecode Safety Audit</text>
              <text x="768" y="213" textAnchor="middle" fill="#5A625B" fontSize="10" fontFamily="monospace">JUMPI dominates SSTORE (opt OFF &amp; ON)</text>
              <line x1="768" y1="168" x2="768" y2="126" stroke="#BD684B" strokeWidth="1.6" markerEnd="url(#fv-arrow-terracotta)" />
            </svg>
          </div>
        </Section>

        {/* Step-by-step interactive inspector */}
        <Section title="Step-by-step round execution" subtitle="Select any stage to inspect plain-language behavior alongside exact inputs and outputs.">
          <div className="grid lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5 space-y-2">
              {WALKTHROUGH.map((w, idx) => {
                const isSel = idx === active
                return (
                  <button
                    key={w.n}
                    type="button"
                    onClick={() => setActive(idx)}
                    className={`w-full text-left px-4 py-3 rounded-md border transition-colors flex items-center gap-3 cursor-pointer ${
                      isSel
                        ? 'bg-[#244C3B] text-[#F7F4EC] border-[#244C3B]'
                        : 'bg-[#EFE8D6]/50 text-[#292F2A] border-[#C2B69A] hover:bg-[#EFE8D6]'
                    }`}
                  >
                    <span
                      className={`mono text-xs font-bold px-2 py-0.5 rounded ${
                        isSel ? 'bg-[#B69A59] text-[#292F2A]' : 'bg-[#E9DFC9] text-[#5A625B]'
                      }`}
                    >
                      {w.n}
                    </span>
                    <div>
                      <div className="text-sm font-semibold">{w.name}</div>
                      <div className={`text-xs mono ${isSel ? 'text-[#E9DFC9]' : 'text-[#5A625B]'}`}>{w.actor}</div>
                    </div>
                  </button>
                )
              })}
            </div>

            <div className="lg:col-span-7 border border-[#C2B69A] bg-[#F7F4EC] rounded-md p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#D9D0BA] pb-3">
                <div>
                  <Tag tone="forest">Step {step.n}</Tag>
                  <h3 className="text-xl font-bold text-[#292F2A] mt-2">{step.name}</h3>
                </div>
                <Link
                  to={step.demo}
                  className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#244C3B] hover:underline"
                >
                  Test this step live <ArrowRightIcon className="w-4 h-4" />
                </Link>
              </div>

              <p className="text-base text-[#292F2A] leading-relaxed">{step.plain}</p>

              <div className="grid sm:grid-cols-2 gap-4 text-sm">
                <div className="bg-[#EFE8D6]/70 border border-[#D9D0BA] rounded p-3.5">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#5A625B] mb-1">Inputs</div>
                  <div className="text-[#292F2A]">{step.inputs}</div>
                </div>
                <div className="bg-[#EFE8D6]/70 border border-[#D9D0BA] rounded p-3.5">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#5A625B] mb-1">Outputs</div>
                  <div className="text-[#292F2A]">{step.outputs}</div>
                </div>
              </div>

              <DisclosurePanel title="Implementation note" subtitle={step.actor} defaultOpen>
                <p className="text-sm text-[#292F2A] mono leading-relaxed">{step.tech}</p>
              </DisclosurePanel>
            </div>
          </div>
        </Section>

        <div className="grid md:grid-cols-2 gap-4">
          <NextStep to="/architecture" label="Technical Architecture & Code Map">
            Detailed technology choices, FastAPI endpoints, and repository layout.
          </NextStep>
          <NextStep to="/demos" label="Run the Interactive Demos">
            Execute each step against the live Python backend.
          </NextStep>
        </div>
      </div>
    </div>
  )
}
