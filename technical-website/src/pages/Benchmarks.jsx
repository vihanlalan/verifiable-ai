import { useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import { ChevronDownIcon } from '../components/Icons'
import { ErrorBox, PageHeader, Section } from '../components/story'
import { Spinner, Tag } from '../components/ui'
import { ATTACK_LABELS, DEFENSE_LABELS, findRow, pct, secs, usePaperSummary } from '../lib/data'

const DEFENSES = ['standard_svd', 'dw_svd', 'krum', 'trimmed_mean', 'bulyan', 'cos_defense', 'fltrust']
const ATTACKS = Object.keys(ATTACK_LABELS)

const LIMITATIONS = [
  {
    title: 'Tier 2 runs off-chain on the aggregator',
    body: 'The DW-SVD decision is computed off-chain and passed to FedVerifyJudge as a scalar score. Each round logs a SHA-256 certificate (tier2_certificate_sha256) of exact statistics so third parties holding the updates can recompute it, but the EVM contract does not re-verify the SVD math itself.',
  },
  {
    title: 'Tier 1 rank bound does not bind in narrow live layers',
    body: 'Tensor-SumCheck restricts update rank to declared samples × epochs. In live multi-sample training rounds, that product exceeds the 64–128 hidden width, so the rank bound binds in the B=4 reference circuit and the wide-layer scaling sweep rather than live 128-wide training rounds.',
  },
  {
    title: 'DW-SVD is weak against subtle final-layer backdoors',
    body: 'DW-SVD achieves 7.5% false exclusions on honest heterogeneous clients and stops 50× scaling (1.6% ASR), but averaged 59.6% ± 52.7% ASR against subtle final-layer backdoors. Bulyan (1.8% ASR) and Trimmed Mean (6.7% ASR) perform significantly better on that attack.',
  },
  {
    title: 'Statistical & threat-model scope',
    body: 'The 175-run grid spans 5 seeds, f = 1 attacker out of 8 clients, and black-box attacks on synthetic writer profiles approximating FEMNIST (only the 5-round pipeline run uses real LEAF-style writer partitions). Gray- and white-box attackers exist in adaptive_attackers.py but are not in this benchmark table.',
  },
  {
    title: 'Compiler audit & via-IR scope',
    body: 'Mutation tests delete require() gates explicitly rather than replaying historical compiler bugs. Compilation with --via-ir is not yet supported by audit_gate.py because via-IR maps every JUMPI to the whole-contract source range.',
  },
  {
    title: 'Ethereum L1 gas cost vs. L2 rollup target',
    body: 'On-chain Groth16 verification (387,712 gas) costs roughly $29 per update on Ethereum L1 under the gas_report.json assumptions (ETH $3,000, 25 gwei). An L2 rollup (~$0.14 per update) is the practical deployment target.',
  },
]

function DefenseChart({ baseline }) {
  const [metric, setMetric] = useState('asr_mean')
  const data = ATTACKS.map((a) => {
    const row = { attack: ATTACK_LABELS[a] }
    for (const d of DEFENSES) row[d] = +((findRow(baseline, d, a)?.[metric] ?? 0) * 100).toFixed(1)
    return row
  })
  const colors = ['#7D847B', '#244C3B', '#B69A59', '#5A625B', '#1E6B4B', '#BD684B', '#292F2A']

  return (
    <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md p-5 space-y-4">
      <div className="flex flex-wrap gap-2">
        {[
          ['asr_mean', 'Attack success rate ↓'],
          ['mta_mean', 'Model test accuracy ↑'],
        ].map(([k, l]) => (
          <button
            key={k}
            type="button"
            onClick={() => setMetric(k)}
            className={`px-3.5 py-1.5 rounded text-sm font-medium border cursor-pointer ${
              metric === k ? 'border-[#244C3B] bg-[#244C3B] text-[#F7F4EC]' : 'border-[#C2B69A] bg-[#EFE8D6]/50 text-[#292F2A]'
            }`}
          >
            {l}
          </button>
        ))}
      </div>

      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#D9D0BA" vertical={false} />
            <XAxis dataKey="attack" stroke="#5A625B" fontSize={12} />
            <YAxis stroke="#5A625B" fontSize={12} unit="%" domain={[0, 100]} />
            <Tooltip
              contentStyle={{ background: '#292F2A', border: '1px solid #C2B69A', borderRadius: 6, color: '#F7F4EC' }}
              formatter={(v) => `${v}%`}
            />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {DEFENSES.map((d, i) => (
              <Bar key={d} dataKey={d} name={DEFENSE_LABELS[d]} fill={colors[i]} radius={[2, 2, 0, 0]} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="text-xs text-[#5A625B]">Mean across 5 seeds · results/baseline_comparison_results.json</div>
    </div>
  )
}

function FullTable({ baseline }) {
  return (
    <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md overflow-x-auto">
      <table className="w-full text-xs mono">
        <thead>
          <tr className="text-left text-[#292F2A] bg-[#E9DFC9] border-b border-[#C2B69A] font-sans uppercase tracking-wider">
            <th className="px-3 py-2.5 font-semibold">Defense</th>
            <th className="px-3 py-2.5 font-semibold">Attack</th>
            <th className="px-3 py-2.5 font-semibold">Accuracy</th>
            <th className="px-3 py-2.5 font-semibold">Attack success</th>
            <th className="px-3 py-2.5 font-semibold">Honest excluded</th>
          </tr>
        </thead>
        <tbody>
          {baseline.results.map((r) => (
            <tr key={r.defense + r.attack} className="border-b border-[#D9D0BA] text-[#292F2A]">
              <td className="px-3 py-2 font-sans font-medium">{DEFENSE_LABELS[r.defense]}</td>
              <td className="px-3 py-2 font-sans">{ATTACK_LABELS[r.attack]}</td>
              <td className="px-3 py-2">{pct(r.mta_mean)} ± {pct(r.mta_std)}</td>
              <td className="px-3 py-2">{pct(r.asr_mean)} ± {pct(r.asr_std)}</td>
              <td className="px-3 py-2">{r.fpr_mean == null ? 'n/a' : `${pct(r.fpr_mean)} ± ${pct(r.fpr_std)}`}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function Benchmarks() {
  const { data, error } = usePaperSummary()
  const [open, setOpen] = useState(0)

  if (error) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <ErrorBox error={error} />
      </div>
    )
  }

  if (!data) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 flex items-center gap-2 text-sm text-[#5A625B]">
        <Spinner /> Loading committed experiment artifacts…
      </div>
    )
  }

  const { baseline_comparison: baseline, sumcheck_benchmark: sc, gas_report: gas, pipeline_telemetry: tel } = data
  const a = sc?.part_a_same_statement

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 space-y-12">
      <PageHeader
        eyebrow="Measured Evidence & Project Scope"
        title="Benchmarks, gas costs, and honest limitations"
        tech="results/baseline_comparison_results.json · sumcheck_benchmark.json · gas_report.json · run_telemetry.json"
      >
        Every figure below is loaded directly from the committed experiment artifacts in the repository—accompanied by a transparent record of
        current boundaries and assumptions.
      </PageHeader>

      {/* Summary KPI strip */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          ['Federated runs in grid', '175', '7 defenses × (4 attacks + control) × 5 seeds'],
          ['Fast vs. deep proof', a ? `${secs(a.tensor_sumcheck.prover_time_s)} vs ${secs(a.groth16.prover_time_s)}` : '—', 'Same 8→4→2 SGD step'],
          [
            'Honest false exclusions',
            `${pct(findRow(baseline, 'standard_svd', ATTACKS[0])?.fpr_mean)} → ${pct(findRow(baseline, 'dw_svd', ATTACKS[0])?.fpr_mean)}`,
            'Standard SVD → DW-SVD',
          ],
          ['5-round FEMNIST pipeline', tel ? `${pct(tel[0].accuracy)} → ${pct(tel.at(-1).accuracy, 2)}` : '—', 'Real writer partitions, sleeper in R5'],
        ].map(([label, value, sub]) => (
          <div key={label} className="border border-[#C2B69A] bg-[#EFE8D6]/55 rounded-md p-4">
            <div className="text-xs text-[#5A625B]">{label}</div>
            <div className="text-xl font-bold mono text-[#244C3B] mt-1">{value}</div>
            <div className="text-[11px] text-[#5A625B] mt-1">{sub}</div>
          </div>
        ))}
      </div>

      <Section title="Tier 2 defense comparison" tech="8 clients, f = 1 attacker, synthetic writer-profile EMNIST partition">
        <DefenseChart baseline={baseline} />
        <details className="group">
          <summary className="cursor-pointer text-sm font-medium text-[#244C3B] hover:underline">
            Expand all 28 benchmark rows with per-seed standard deviations
          </summary>
          <div className="mt-3">
            <FullTable baseline={baseline} />
          </div>
        </details>
      </Section>

      <Section title="Tier 3 on-chain gas report" tech="results/gas_report.json · py-evm">
        <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs uppercase tracking-wider text-[#292F2A] bg-[#E9DFC9] border-b border-[#C2B69A]">
                <th className="px-4 py-2.5 font-semibold">Operation</th>
                <th className="px-4 py-2.5 font-semibold text-right">Gas used</th>
                <th className="px-4 py-2.5 font-semibold text-right">L1 est. (USD)</th>
                <th className="px-4 py-2.5 font-semibold text-right">L2 est. (USD)</th>
              </tr>
            </thead>
            <tbody>
              {gas.operations.map((o) => (
                <tr key={o.operation} className="border-b border-[#D9D0BA] text-[#292F2A]">
                  <td className="px-4 py-2 mono text-xs">{o.operation}</td>
                  <td className="px-4 py-2 mono text-right">{o.gas_used.toLocaleString()}</td>
                  <td className="px-4 py-2 mono text-right">${o.l1_cost_usd.toFixed(2)}</td>
                  <td className="px-4 py-2 mono text-right">${o.l2_cost_usd.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title="Implementation status & model-agnostic support">
        <div className="grid md:grid-cols-2 gap-6">
          <div className="border border-[#C2B69A] bg-[#EFE8D6]/45 rounded-md p-5 space-y-2">
            <Tag tone="forest">Implemented & Verified</Tag>
            <h3 className="text-base font-bold text-[#292F2A]">Supports both vision MLPs and graph neural networks</h3>
            <p className="text-sm text-[#292F2A] leading-relaxed">
              <span className="mono text-xs">FederatedServer</span> treats model weights as opaque dictionaries, driving both the 784→128→10
              handwriting MLP (<span className="mono text-xs">run_mlp.py</span>) and a <span className="mono text-xs">GraphSAGE</span> model
              on <span className="mono text-xs">ogbn-arxiv</span> (<span className="mono text-xs">run_graphsage.py</span>) with zero server
              changes.
            </p>
          </div>
          <div className="border border-[#C2B69A] bg-[#EFE8D6]/45 rounded-md p-5 space-y-2">
            <Tag tone="brass">Optional Build Artifact</Tag>
            <h3 className="text-base font-bold text-[#292F2A]">Groth16 circuit compilation</h3>
            <p className="text-sm text-[#292F2A] leading-relaxed">
              The repository tracks all Circom circuits (<span className="mono text-xs">fedverify/security/circuits/*.circom</span>) and the
              exported Solidity verifier (<span className="mono text-xs">GradientStepVerifier.sol</span>). Large generated binaries (
              <span className="mono text-xs">.zkey</span>, <span className="mono text-xs">.wasm</span>) are gitignored and rebuilt on demand
              via <span className="mono text-xs">fedverify/security/circuits/README.md</span>.
            </p>
          </div>
        </div>
      </Section>

      <Section title="Honest limitations and future improvements" tech="paper/main.tex · README.md">
        <div className="border border-[#C2B69A] rounded-md divide-y divide-[#D9D0BA] bg-[#F7F4EC]">
          {LIMITATIONS.map((l, i) => {
            const isOpen = open === i
            return (
              <div key={l.title}>
                <button
                  type="button"
                  onClick={() => setOpen(isOpen ? null : i)}
                  aria-expanded={isOpen}
                  className="w-full flex justify-between items-center px-5 py-3.5 text-left hover:bg-[#EFE8D6]/50 transition-colors cursor-pointer"
                >
                  <span className="text-sm sm:text-base font-semibold text-[#292F2A]">{l.title}</span>
                  <ChevronDownIcon className={`w-4 h-4 text-[#5A625B] shrink-0 transition-transform ${isOpen ? 'rotate-180' : ''}`} />
                </button>
                {isOpen && <p className="px-5 pb-4 text-sm text-[#5A625B] leading-relaxed">{l.body}</p>}
              </div>
            )
          })}
        </div>
      </Section>
    </div>
  )
}
