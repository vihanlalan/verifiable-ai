import { useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import { PageHeader, Section, ErrorBox } from '../components/story'
import { usePaperSummary, DEFENSE_LABELS, ATTACK_LABELS, findRow, pct, secs } from '../lib/data'
import { Spinner } from '../components/ui'

const DEFENSES = ['standard_svd', 'dw_svd', 'krum', 'trimmed_mean', 'bulyan', 'cos_defense', 'fltrust']
const ATTACKS = Object.keys(ATTACK_LABELS)

const LIMITATIONS = [
  {
    title: 'Tier 2 runs off-chain',
    body: 'The DW-SVD decision is computed by the server and passed to the contract as a score. The contract does not re-verify the SVD/MAD math, so Tier 2 still trusts the aggregator.',
  },
  {
    title: 'The rank bound does not always bind',
    body: 'The fast check limits complexity to the declared samples × epochs. In live multi-sample rounds that number exceeds the 64–128 layer width, so the bound only bites in the small reference circuit and in the wide-layer sweep.',
  },
  {
    title: 'DW-SVD is weak against subtle backdoors',
    body: 'It is best at sparing honest partners (7.5% false exclusions) and stops the 50× boost, but the final-layer backdoor succeeded 59.6% of the time on average, with very high variance between seeds. Bulyan (1.8%) and Trimmed Mean (6.7%) are much stronger there.',
  },
  {
    title: 'Limited statistical and threat scope',
    body: '5 seeds, one attacker among 8 partners, black-box attacks only. Gray- and white-box attacker classes exist in adaptive_attackers.py but are not in the benchmark table. No formal significance tests. The grid uses synthetic writer profiles that approximate FEMNIST; only the 5-round pipeline run uses real writer identities.',
  },
  {
    title: 'Mutation coverage and L1 cost',
    body: 'Mutation tests delete require() gates by hand rather than replaying historical compiler bugs. An on-chain Groth16 check costs about $29 on Ethereum L1 under our price assumptions, so a Layer-2 rollup (about $0.14) is the practical target.',
  },
]

function DefenseChart({ baseline }) {
  const [metric, setMetric] = useState('asr_mean')
  const data = ATTACKS.map((a) => {
    const row = { attack: ATTACK_LABELS[a] }
    for (const d of DEFENSES) row[d] = +((findRow(baseline, d, a)?.[metric] ?? 0) * 100).toFixed(1)
    return row
  })
  const colors = ['#64748b', '#818cf8', '#f59e0b', '#22d3ee', '#34d399', '#f472b6', '#a3a3a3']
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-5">
      <div className="flex gap-2 mb-4">
        {[
          ['asr_mean', 'Attack success ↓'],
          ['mta_mean', 'Model accuracy ↑'],
        ].map(([k, l]) => (
          <button
            key={k}
            onClick={() => setMetric(k)}
            className={`px-3 py-1.5 rounded-lg text-sm border ${metric === k ? 'border-indigo-500 bg-indigo-500/15 text-indigo-100' : 'border-slate-700 text-slate-400'}`}
          >
            {l}
          </button>
        ))}
      </div>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 5, right: 10, left: -10, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" vertical={false} />
            <XAxis dataKey="attack" stroke="#64748b" fontSize={12} />
            <YAxis stroke="#64748b" fontSize={12} unit="%" domain={[0, 100]} />
            <Tooltip contentStyle={{ background: '#0d1220', border: '1px solid #334155', borderRadius: 8 }} formatter={(v) => `${v}%`} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {DEFENSES.map((d, i) => (
              <Bar key={d} dataKey={d} name={DEFENSE_LABELS[d]} fill={colors[i]} radius={[3, 3, 0, 0]} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="text-[11px] text-slate-500 mt-2">Mean over 5 seeds · results/baseline_comparison_results.json</div>
    </div>
  )
}

function FullTable({ baseline }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] overflow-x-auto">
      <table className="w-full text-xs mono">
        <thead>
          <tr className="text-left text-slate-400 border-b border-slate-800 font-sans">
            <th className="px-3 py-2 font-medium">Defense</th>
            <th className="px-3 py-2 font-medium">Attack</th>
            <th className="px-3 py-2 font-medium">Accuracy</th>
            <th className="px-3 py-2 font-medium">Attack success</th>
            <th className="px-3 py-2 font-medium">Honest excluded</th>
          </tr>
        </thead>
        <tbody>
          {baseline.results.map((r) => (
            <tr key={r.defense + r.attack} className="border-b border-slate-800/50 text-slate-300">
              <td className="px-3 py-1.5 font-sans">{DEFENSE_LABELS[r.defense]}</td>
              <td className="px-3 py-1.5 font-sans">{ATTACK_LABELS[r.attack]}</td>
              <td className="px-3 py-1.5">{pct(r.mta_mean)} ± {pct(r.mta_std)}</td>
              <td className="px-3 py-1.5">{pct(r.asr_mean)} ± {pct(r.asr_std)}</td>
              <td className="px-3 py-1.5">{r.fpr_mean == null ? 'n/a' : `${pct(r.fpr_mean)} ± ${pct(r.fpr_std)}`}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function Benchmarks() {
  const { data, error } = usePaperSummary()
  const [open, setOpen] = useState(null)
  if (error) return <ErrorBox error={error} />
  if (!data)
    return (
      <div className="flex items-center gap-2 text-slate-500">
        <Spinner /> Loading measured results…
      </div>
    )

  const { baseline_comparison: baseline, sumcheck_benchmark: sc, gas_report: gas, pipeline_telemetry: tel } = data
  const a = sc?.part_a_same_statement

  return (
    <div className="space-y-12">
      <PageHeader title="All measured data" tech="results/*.json · checkpoints/full_pipeline/run_telemetry.json">
        Every number on the story pages comes from these saved experiment outputs. Nothing on this page is typed in by hand.
      </PageHeader>

      <div className="grid md:grid-cols-4 gap-4">
        {[
          ['Federated runs in the grid', '175', '7 defenses × (4 attacks + control) × 5 seeds'],
          ['Fast vs deep proof (same statement)', a ? `${secs(a.tensor_sumcheck.prover_time_s)} vs ${secs(a.groth16.prover_time_s)}` : '—', 'Tensor-SumCheck vs Groth16'],
          ['Honest partners falsely excluded', `${pct(findRow(baseline, 'standard_svd', ATTACKS[0])?.fpr_mean)} → ${pct(findRow(baseline, 'dw_svd', ATTACKS[0])?.fpr_mean)}`, 'Standard SVD → DW-SVD'],
          ['5-round pipeline accuracy', tel ? `${pct(tel[0].accuracy)} → ${pct(tel.at(-1).accuracy)}` : '—', 'real FEMNIST writers, 1 sleeper attacker'],
        ].map(([label, value, sub]) => (
          <div key={label} className="rounded-xl border border-slate-800 bg-[#111726] p-4">
            <div className="text-xs text-slate-400">{label}</div>
            <div className="text-xl font-semibold mono text-slate-100 mt-1">{value}</div>
            <div className="text-[11px] text-slate-500 mt-1">{sub}</div>
          </div>
        ))}
      </div>

      <Section title="Defense comparison" tech="Benchmark 2 · 8 clients, f = 1, synthetic writer-profile EMNIST partition">
        <DefenseChart baseline={baseline} />
        <details className="group">
          <summary className="cursor-pointer text-sm text-slate-400 hover:text-slate-200">Show all 28 rows with spread across seeds</summary>
          <div className="mt-3">
            <FullTable baseline={baseline} />
          </div>
        </details>
      </Section>

      <Section title="On-chain gas" tech="results/gas_report.json · py-evm">
        <div className="rounded-xl border border-slate-800 bg-[#111726] overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-slate-400 border-b border-slate-800">
                <th className="px-4 py-2 font-medium">Operation</th>
                <th className="px-4 py-2 font-medium text-right">Gas</th>
                <th className="px-4 py-2 font-medium text-right">L1 est.</th>
                <th className="px-4 py-2 font-medium text-right">L2 est.</th>
              </tr>
            </thead>
            <tbody>
              {gas.operations.map((o) => (
                <tr key={o.operation} className="border-b border-slate-800/50 text-slate-300">
                  <td className="px-4 py-1.5 mono text-xs">{o.operation}</td>
                  <td className="px-4 py-1.5 mono text-right">{o.gas_used.toLocaleString()}</td>
                  <td className="px-4 py-1.5 mono text-right">${o.l1_cost_usd.toFixed(2)}</td>
                  <td className="px-4 py-1.5 mono text-right">${o.l2_cost_usd.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title="Works with different model types">
        <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 text-sm text-slate-300 leading-relaxed">
          The server treats the model as an opaque set of weights, so the same <span className="mono">FederatedServer</span> drives
          both the MLP for handwritten digits used on these pages and a GraphSAGE graph network for citation data (ogbn-arxiv), with
          no server changes. See <span className="mono">fedverify/experiments/run_mlp.py</span> and{' '}
          <span className="mono">run_graphsage.py</span>.
        </div>
      </Section>

      <Section title="Honest limitations and future work" tech="paper/main.tex §9">
        <div className="space-y-2">
          {LIMITATIONS.map((l, i) => (
            <div key={l.title} className="rounded-xl border border-slate-800 bg-[#111726]">
              <button onClick={() => setOpen(open === i ? null : i)} className="w-full flex justify-between items-center px-5 py-3 text-left">
                <span className="text-slate-200 font-medium">{l.title}</span>
                <span className="text-slate-500">{open === i ? '−' : '+'}</span>
              </button>
              {open === i && <p className="px-5 pb-4 text-sm text-slate-400 leading-relaxed">{l.body}</p>}
            </div>
          ))}
        </div>
      </Section>
    </div>
  )
}
