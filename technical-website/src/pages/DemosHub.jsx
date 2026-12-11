import { Link } from 'react-router-dom'
import { ArrowRightIcon, AuditLockIcon, ChainIcon, FilterIcon, PlayIcon, ReceiptIcon } from '../components/Icons'
import { Callout, PageHeader } from '../components/story'
import { Tag } from '../components/ui'

const DEMOS = [
  {
    to: '/demos/pipeline',
    number: 'Lab 01',
    title: 'End-to-End 5-Round Hospital Run',
    icon: PlayIcon,
    timing: 'Instant replay · Optional 3–4 min live re-run',
    mode: 'Recorded + Live PyTorch',
    goal: 'Watch four honest hospitals and one sleeper attacker train a shared handwriting model over five rounds.',
    outcome: 'See how Tier 2 drops the Round-5 attacker (score 42.15 vs 5.68) while preserving 94.94% accuracy—and honestly shows Round 1–4 false alarms.',
  },
  {
    to: '/receipt-check',
    number: 'Lab 02',
    title: 'Tier 1 · Receipt Check (Tensor-SumCheck vs Groth16)',
    icon: ReceiptIcon,
    timing: 'Instant (<50 ms) for Tensor-SumCheck',
    mode: 'Live Backend Proof',
    goal: 'Test an honest partner, a fake-math cheater, and a sneaky label poisoner to see what a math proof catches—and what it misses.',
    outcome: 'Fake-math numbers are rejected immediately by rank bounds; honest-math label poisoning passes Tier 1, proving why Tier 2 is needed.',
  },
  {
    to: '/peer-filter',
    number: 'Lab 03',
    title: 'Tier 2 · Peer Filter & Attack-vs-Defense Lab',
    icon: FilterIcon,
    timing: 'Instant slider · 30–90 s live 7-client MNIST run',
    mode: 'Interactive + Live Training',
    goal: 'Drag the self-masking loudness slider, then run a live 7-partner federated training simulation pitting attacks against 8 defenses.',
    outcome: 'Observe how Median/MAD resists 50× scaling while comparing DW-SVD against Bulyan, Trimmed Mean, Krum, CosDefense, and FLTrust.',
  },
  {
    to: '/blockchain-judge',
    number: 'Lab 04',
    title: 'Tier 3 · Blockchain Judge, Lineage & Merkle Audit',
    icon: ChainIcon,
    timing: 'Instant py-evm transactions',
    mode: 'Live EVM + Recorded Lineage',
    goal: 'Deploy FedVerifyJudge on an in-process Ethereum VM, stake partner deposits, slash an attacker, tamper-test BMLP history, and audit one weight.',
    outcome: 'See real gas accounting, hash-chain invalidation, and single-weight Merkle proofs without putting millions of weights on-chain.',
  },
  {
    to: '/safety-audit',
    number: 'Lab 05',
    title: 'Compiler Safety Inspector (Gate Dominance)',
    icon: AuditLockIcon,
    timing: '~45–90 s live solc + mutation suite',
    mode: 'Live Bytecode Audit',
    goal: 'Disassemble compiled EVM bytecode (optimizer OFF & ON) and deliberately delete require() locks to verify the auditor catches every mutant.',
    outcome: 'Confirms 6/6 mutation checks across submitUpdate, commitModel, and slashClient.',
  },
]

export default function DemosHub() {
  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 space-y-10">
      <PageHeader
        eyebrow="Interactive Demonstrations"
        title="Experience every FedVerify defense live"
        tech="FastAPI + PyTorch + Tensor-SumCheck + py-evm + solc bytecode auditor"
      >
        Each lab starts with an everyday scenario, runs real backend computation, and reveals the technical outcome step by step. Pick any
        demonstration below or use the lab bar above to move in sequence.
      </PageHeader>

      <Callout tone="info" title="Real backend execution vs. recorded artifacts">
        Every button in these labs invokes real Python, PyTorch, <span className="mono text-xs">py-evm</span>, or{' '}
        <span className="mono text-xs">solc</span> execution on the FastAPI server. Recorded data (such as the 5-round replay and 175-run
        scorecard) is clearly labeled with its source JSON file, and illustrative widgets (such as the self-masking slider) are marked as
        illustrations.
      </Callout>

      <div className="grid md:grid-cols-2 gap-6">
        {DEMOS.map((d) => {
          const Icon = d.icon
          return (
            <Link
              key={d.to}
              to={d.to}
              className="group border border-[#C2B69A] bg-[#EFE8D6]/50 hover:bg-[#EFE8D6] hover:border-[#244C3B] rounded-md p-6 flex flex-col justify-between gap-5 transition-colors"
            >
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-[#244C3B]">
                    <Icon className="w-4 h-4" />
                    {d.number}
                  </span>
                  <Tag tone="neutral">{d.mode}</Tag>
                </div>
                <h2 className="text-lg font-bold text-[#292F2A]">{d.title}</h2>
                <p className="text-sm text-[#292F2A] leading-relaxed">{d.goal}</p>
                <p className="text-xs text-[#5A625B] leading-relaxed border-t border-[#D9D0BA] pt-2.5">
                  <strong className="text-[#292F2A]">What you will observe:</strong> {d.outcome}
                </p>
              </div>
              <div className="flex items-center justify-between text-xs pt-1">
                <span className="text-[#5A625B] mono">{d.timing}</span>
                <span className="inline-flex items-center gap-1 font-semibold text-[#244C3B] group-hover:translate-x-0.5 transition-transform">
                  Open lab <ArrowRightIcon className="w-4 h-4" />
                </span>
              </div>
            </Link>
          )
        })}
      </div>
    </div>
  )
}
