import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRightIcon, AuditLockIcon, ChainIcon, FilterIcon, PlayIcon, ReceiptIcon } from '../components/Icons'
import { DisclosurePanel, Tag } from '../components/ui'
import { pct, secs, usePaperSummary } from '../lib/data'

const PIPELINE_STEPS = [
  {
    id: 'local',
    step: '00',
    title: 'Private Local Training',
    summary: 'Hospitals or banks train on private data and share only numeric updates.',
    problem: 'Raw records stay private, so the coordinator cannot inspect what data produced an update.',
    approach: 'Participants lock an ETH deposit on-chain before training, creating financial accountability.',
    tech: 'FederatedClient.train() · PyTorch MLP / GraphSAGE',
    demoTo: '/demos/pipeline',
    demoLabel: 'Watch 5-round run',
  },
  {
    id: 'tier1',
    step: '01',
    title: 'Receipt Check (Tier 1)',
    summary: 'Proves the update came from real training math—in milliseconds.',
    problem: 'Full zero-knowledge proofs take ~23 s on a tiny 8→4→2 step, while naive fast checks allow forged noise.',
    approach: 'Tensor-SumCheck binds update rank to the declared sample count in ~2.9 ms; suspicious updates escalate to Groth16.',
    tech: 'TensorSumCheckProver · Groth16 zk-SNARK (91,074 constraints)',
    demoTo: '/receipt-check',
    demoLabel: 'Try Receipt Check lab',
  },
  {
    id: 'tier2',
    step: '02',
    title: 'Peer Filter (Tier 2)',
    summary: 'Spots coordinated sabotage without punishing honest diversity.',
    problem: 'Valid math does not prove honest labels. Naive outlier rules wrongly drop 35.6% of unusual honest partners or fail to self-masking.',
    approach: 'Distribution-Whitened SVD (DW-SVD) with Median/MAD scoring resists 50× scaling and cuts false exclusions to 7.5%.',
    tech: 'SpectralFilter · DW-SVD + Median/MAD + SHA-256 certificate',
    demoTo: '/peer-filter',
    demoLabel: 'Try Peer Filter lab',
  },
  {
    id: 'tier3',
    step: '03',
    title: 'Blockchain Judge (Tier 3)',
    summary: 'Records version history, verifies proofs on-chain, and slashes cheaters.',
    problem: 'A central server can silently alter logs or forgive malicious participants without leaving evidence.',
    approach: 'FedVerifyJudge verifies Groth16 proofs on py-evm, chains BMLP model commits, settles single-weight Merkle disputes, and slashes deposits.',
    tech: 'FedVerifyJudge.sol · Groth16Verifier.sol · ParameterMerkle',
    demoTo: '/blockchain-judge',
    demoLabel: 'Try Blockchain Judge',
  },
  {
    id: 'audit',
    step: '04',
    title: 'Safety Inspector',
    summary: 'Verifies compiled contract bytecode still enforces every security check.',
    problem: 'Solidity source audits do not inspect what the compiler optimizer emits in final EVM bytecode.',
    approach: 'Dominator-tree analysis on disassembled bytecode with optimizer OFF and ON, validated by 6/6 gate-deletion mutation tests.',
    tech: 'scripts/gate_dominance.py · mutation_test_judge.py',
    demoTo: '/safety-audit',
    demoLabel: 'Run Safety Inspector',
  },
]

export default function Home() {
  const [activeId, setActiveId] = useState('tier2')
  const { data } = usePaperSummary()
  const activeStage = PIPELINE_STEPS.find((s) => s.id === activeId) || PIPELINE_STEPS[2]

  const sc = data?.sumcheck_benchmark?.part_a_same_statement
  const tel = data?.pipeline_telemetry
  const baseline = data?.baseline_comparison
  const stdFpr = baseline?.results?.find((r) => r.defense === 'standard_svd' && r.attack === 'targeted_label_flip')?.fpr_mean
  const dwFpr = baseline?.results?.find((r) => r.defense === 'dw_svd' && r.attack === 'targeted_label_flip')?.fpr_mean

  return (
    <div>
      {/* Hero Band — Ivory */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-12 pb-16 lg:pt-16 lg:pb-20">
        <div className="grid lg:grid-cols-12 gap-10 lg:gap-12 items-start">
          <div className="lg:col-span-7 space-y-6">
            <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.08em] text-[#244C3B]">
              <span className="inline-block w-6 h-px bg-[#B69A59]" />
              Three-Tier Verifiable Federated Learning
            </div>
            <h1 className="text-4xl sm:text-5xl font-bold text-[#292F2A] leading-[1.1] tracking-tight">
              Train shared AI across organizations—without trusting every participant.
            </h1>
            <p className="text-base sm:text-lg text-[#5A625B] leading-relaxed max-w-2xl">
              When hospitals or banks train one model together without sharing private records, the coordinator only sees numeric updates. One
              malicious partner can poison labels and amplify its update 50× to hijack the model. <strong className="text-[#292F2A]">FedVerify 2.0</strong>{' '}
              screens every update through cryptographic math checks, robust peer filtering, and an on-chain audit trail.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                to="/demos"
                className="inline-flex items-center gap-2 px-5 py-3 rounded-md text-sm font-semibold bg-[#244C3B] hover:bg-[#1B3A2D] text-[#F7F4EC] transition-colors"
              >
                <PlayIcon className="w-4 h-4" />
                Explore Interactive Demos
              </Link>
              <Link
                to="/problem"
                className="inline-flex items-center gap-2 px-5 py-3 rounded-md text-sm font-semibold bg-[#E9DFC9] hover:bg-[#DDD0B3] text-[#292F2A] border border-[#C2B69A] transition-colors"
              >
                Understand the Problem
                <ArrowRightIcon className="w-4 h-4" />
              </Link>
            </div>

            <div className="pt-4 border-t border-[#D9D0BA] grid grid-cols-3 gap-6 max-w-xl">
              <div>
                <div className="text-xs text-[#5A625B]">Tier 1 Proof Speed</div>
                <div className="text-xl font-bold mono text-[#244C3B] mt-0.5">
                  {sc ? secs(sc.tensor_sumcheck.prover_time_s) : '2.9 ms'}
                </div>
                <div className="text-[11px] text-[#5A625B]">vs {sc ? secs(sc.groth16.prover_time_s) : '23.36 s'} Groth16</div>
              </div>
              <div>
                <div className="text-xs text-[#5A625B]">Honest False Alarms</div>
                <div className="text-xl font-bold mono text-[#244C3B] mt-0.5">
                  {stdFpr != null && dwFpr != null ? `${pct(stdFpr)} → ${pct(dwFpr)}` : '35.6% → 7.5%'}
                </div>
                <div className="text-[11px] text-[#5A625B]">175-run defense grid</div>
              </div>
              <div>
                <div className="text-xs text-[#5A625B]">5-Round Accuracy</div>
                <div className="text-xl font-bold mono text-[#244C3B] mt-0.5">
                  {tel ? pct(tel.at(-1).accuracy, 2) : '94.94%'}
                </div>
                <div className="text-[11px] text-[#5A625B]">Sleeper attacker blocked</div>
              </div>
            </div>
          </div>

          {/* Interactive Pipeline Overview Panel */}
          <div className="lg:col-span-5 border border-[#C2B69A] bg-[#EFE8D6] rounded-md p-6 space-y-5">
            <div className="flex items-center justify-between border-b border-[#D9D0BA] pb-3">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-[#6D5623]">Interactive Architecture</div>
                <div className="text-sm font-semibold text-[#292F2A]">Select any verification stage</div>
              </div>
              <Tag tone="forest">5 Stages</Tag>
            </div>

            <div className="space-y-2">
              {PIPELINE_STEPS.map((s) => {
                const selected = s.id === activeId
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => setActiveId(s.id)}
                    className={`w-full text-left px-3.5 py-2.5 rounded border transition-colors flex items-center justify-between gap-3 cursor-pointer ${
                      selected
                        ? 'bg-[#244C3B] border-[#244C3B] text-[#F7F4EC]'
                        : 'bg-[#F7F4EC] border-[#D9D0BA] text-[#292F2A] hover:border-[#244C3B]/50'
                    }`}
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <span
                        className={`mono text-xs font-semibold px-1.5 py-0.5 rounded ${
                          selected ? 'bg-[#B69A59] text-[#292F2A]' : 'bg-[#E9DFC9] text-[#5A625B]'
                        }`}
                      >
                        {s.step}
                      </span>
                      <div className="truncate">
                        <div className="text-sm font-semibold truncate">{s.title}</div>
                        <div className={`text-xs truncate ${selected ? 'text-[#E9DFC9]' : 'text-[#5A625B]'}`}>{s.summary}</div>
                      </div>
                    </div>
                    <ArrowRightIcon className={`w-4 h-4 shrink-0 ${selected ? 'text-[#B69A59]' : 'text-[#5A625B]'}`} />
                  </button>
                )
              })}
            </div>

            <div className="bg-[#292F2A] text-[#F7F4EC] rounded p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-[#B69A59]">Stage {activeStage.step} Spotlight</span>
                <Link to={activeStage.demoTo} className="text-xs font-medium text-[#E9DFC9] hover:text-white underline underline-offset-2">
                  {activeStage.demoLabel} →
                </Link>
              </div>
              <p className="text-xs text-[#E9DFC9] leading-relaxed">
                <strong className="text-white">Why needed:</strong> {activeStage.problem}
              </p>
              <p className="text-xs text-[#E9DFC9] leading-relaxed">
                <strong className="text-white">Solution:</strong> {activeStage.approach}
              </p>
              <div className="text-[11px] mono text-[#B69A59] pt-1 border-t border-white/10">{activeStage.tech}</div>
            </div>
          </div>
        </div>
      </section>

      {/* Everyday Study-Group Explanation — Warm Sand Band */}
      <section className="bg-[#E9DFC9] border-y border-[#D9D0BA]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-14 space-y-8">
          <div className="max-w-2xl space-y-2">
            <div className="text-xs font-semibold uppercase tracking-[0.08em] text-[#244C3B]">Plain-Language Overview</div>
            <h2 className="text-2xl sm:text-3xl font-bold text-[#292F2A]">Think of it like a study group with strict verification</h2>
            <p className="text-sm sm:text-base text-[#5A625B]">
              You do not need a background in cryptography or machine learning to see why every layer exists.
            </p>
          </div>

          <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
            <div className="border-t-2 border-[#244C3B] pt-4 space-y-2">
              <div className="flex items-center gap-2 text-[#244C3B] font-semibold text-sm">
                <ReceiptIcon className="w-4 h-4" />
                1. Receipt Check
              </div>
              <p className="text-sm text-[#292F2A] leading-relaxed">
                Checks each participant’s work receipt: did they actually perform real training steps, or invent random numbers?
              </p>
            </div>
            <div className="border-t-2 border-[#BD684B] pt-4 space-y-2">
              <div className="flex items-center gap-2 text-[#BD684B] font-semibold text-sm">
                <FilterIcon className="w-4 h-4" />
                2. Peer Comparison
              </div>
              <p className="text-sm text-[#292F2A] leading-relaxed">
                Compares notes across partners: even if the math was honest, is someone quietly teaching the AI false answers?
              </p>
            </div>
            <div className="border-t-2 border-[#B69A59] pt-4 space-y-2">
              <div className="flex items-center gap-2 text-[#6D5623] font-semibold text-sm">
                <ChainIcon className="w-4 h-4" />
                3. Public Notary
              </div>
              <p className="text-sm text-[#292F2A] leading-relaxed">
                Stamps every model version into a hash-linked ledger and confiscates deposits from proven cheaters.
              </p>
            </div>
            <div className="border-t-2 border-[#292F2A] pt-4 space-y-2">
              <div className="flex items-center gap-2 text-[#292F2A] font-semibold text-sm">
                <AuditLockIcon className="w-4 h-4" />
                4. Bytecode Lock Audit
              </div>
              <p className="text-sm text-[#292F2A] leading-relaxed">
                Checks the compiled machine code of the smart-contract notary to prove security locks were not compiled away.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Navigation Paths — Ivory */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 space-y-10">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-[#D9D0BA] pb-4">
          <div>
            <div className="text-xs font-semibold uppercase tracking-[0.08em] text-[#244C3B]">Where to Go Next</div>
            <h2 className="text-2xl sm:text-3xl font-bold text-[#292F2A] mt-1">Explore at your own depth</h2>
          </div>
          <p className="text-sm text-[#5A625B] max-w-md">
            Start with everyday scenarios, jump straight into live backend demonstrations, or inspect the engineering internals.
          </p>
        </div>

        <div className="grid md:grid-cols-3 gap-6">
          <Link
            to="/problem"
            className="group border border-[#C2B69A] bg-[#EFE8D6]/50 hover:bg-[#EFE8D6] hover:border-[#244C3B] rounded-md p-6 flex flex-col justify-between gap-6 transition-colors"
          >
            <div className="space-y-2">
              <Tag tone="terracotta">For Everyone</Tag>
              <h3 className="text-lg font-bold text-[#292F2A] pt-1">Why Federated AI Needs Verification</h3>
              <p className="text-sm text-[#5A625B] leading-relaxed">
                Walk through a five-hospital scenario to see how poisoned updates, scaling attacks, and honest data diversity collide.
              </p>
            </div>
            <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#244C3B] group-hover:translate-x-0.5 transition-transform">
              Read Why It Matters <ArrowRightIcon className="w-4 h-4" />
            </span>
          </Link>

          <Link
            to="/demos"
            className="group border border-[#244C3B] bg-[#244C3B] text-[#F7F4EC] hover:bg-[#1B3A2D] rounded-md p-6 flex flex-col justify-between gap-6 transition-colors"
          >
            <div className="space-y-2">
              <Tag tone="brass" className="bg-[#B69A59] text-[#292F2A] border-[#B69A59]">For Examiners</Tag>
              <h3 className="text-lg font-bold text-[#F7F4EC] pt-1">Interactive Live Demonstrations</h3>
              <p className="text-sm text-[#E9DFC9] leading-relaxed">
                Test each tier live against the Python backend: run Tensor-SumCheck, simulate attacks, deploy py-evm contracts, and audit bytecode.
              </p>
            </div>
            <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#E9DFC9] group-hover:translate-x-0.5 transition-transform">
              Open Demo Hub <ArrowRightIcon className="w-4 h-4" />
            </span>
          </Link>

          <Link
            to="/architecture"
            className="group border border-[#C2B69A] bg-[#EFE8D6]/50 hover:bg-[#EFE8D6] hover:border-[#244C3B] rounded-md p-6 flex flex-col justify-between gap-6 transition-colors"
          >
            <div className="space-y-2">
              <Tag tone="neutral">For Technical Evaluators</Tag>
              <h3 className="text-lg font-bold text-[#292F2A] pt-1">Architecture, Benchmarks & Scope</h3>
              <p className="text-sm text-[#5A625B] leading-relaxed">
                Inspect the real Python, Circom, Solidity, and FastAPI modules, measured 175-run grid outcomes, gas figures, and honest limitations.
              </p>
            </div>
            <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#244C3B] group-hover:translate-x-0.5 transition-transform">
              Inspect Architecture <ArrowRightIcon className="w-4 h-4" />
            </span>
          </Link>
        </div>

        <DisclosurePanel title="What is real vs. recorded vs. illustrative on this site?">
          <p>
            Every interactive lab triggers real code in <span className="mono text-xs">backend/routers/</span>: live PyTorch MNIST/FEMNIST
            training, real <span className="mono text-xs">TensorSumCheckProver</span> proofs, real <span className="mono text-xs">py-evm</span>{' '}
            transactions, and real <span className="mono text-xs">solc</span> dominator-tree audits. All benchmark tables and the 5-round replay
            load committed JSON artifacts from <span className="mono text-xs">results/</span> and{' '}
            <span className="mono text-xs">checkpoints/full_pipeline/</span>. Any interactive educational illustration (such as the self-masking
            slider or BMLP tamper preview) is explicitly labeled as an illustration.
          </p>
        </DisclosurePanel>
      </section>
    </div>
  )
}
