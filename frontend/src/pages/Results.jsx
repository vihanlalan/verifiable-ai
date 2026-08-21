import { useEffect, useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import { api } from '../api'
import { Card, Badge, Spinner } from '../components/ui'

export default function Results() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.resultsSummary().then(setData).catch((e) => setError(String(e)))
  }, [])

  if (error) return <Card title="Failed to load results" className="border-rose-800"><pre className="text-xs text-rose-400">{error}</pre></Card>
  if (!data) return <div className="flex items-center gap-2 text-slate-400"><Spinner /> Loading recorded experiment results...</div>

  const { baseline_comparison, scale_test, adaptive_attack_eval, spectral_fpr_study } = data

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">Benchmarks & Recorded Results</h1>
        <p className="text-slate-400 mt-2 max-w-3xl">
          Parsed directly from results/logs/*.log and results/spectral_fpr_study.csv — the actual
          output of the Phase-2 experiment scripts, not hand-entered numbers. Re-run any of these
          live with different parameters on the FL Defense Lab page.
        </p>
      </div>

      <Card title="Baseline aggregator comparison" subtitle={baseline_comparison.attack + ' — 7 clients, 8 rounds'}>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={baseline_comparison.rows}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
            <XAxis dataKey="aggregator" stroke="#64748b" fontSize={12} />
            <YAxis domain={[0, 1]} stroke="#64748b" fontSize={12} />
            <Tooltip contentStyle={{ background: '#111726', border: '1px solid #1f2937', fontSize: 12 }} />
            <Bar dataKey="final_accuracy" fill="#818cf8" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </Card>

      <Card title="Scale test" subtitle={`${scale_test.num_clients} clients, ${scale_test.num_malicious} malicious (15%)`}>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-slate-500 text-left border-b border-slate-800">
                <th className="py-1.5 pr-4">Aggregator</th>
                <th className="py-1.5 pr-4">Final accuracy</th>
                <th className="py-1.5">Malicious-client detection (rounds flagged/total)</th>
              </tr>
            </thead>
            <tbody>
              {scale_test.rows.map((r) => (
                <tr key={r.aggregator} className="border-b border-slate-800/50">
                  <td className="py-1.5 pr-4 text-slate-300 mono">{r.aggregator}</td>
                  <td className="py-1.5 pr-4 text-slate-400 mono">{r.final_accuracy.toFixed(4)}</td>
                  <td className="py-1.5 text-slate-400 mono">
                    {Object.entries(r.detection).map(([c, d]) => `${c}:${d.flagged}/${d.total}`).join('  ')}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="Adaptive attack evasion" subtitle="Naive vs. norm-bounded vs. adaptive-norm attacker against SpectralFilter">
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-slate-500 text-left border-b border-slate-800">
                <th className="py-1.5 pr-4">Attack</th>
                <th className="py-1.5 pr-4">Final accuracy</th>
                <th className="py-1.5 pr-4">Rounds flagged</th>
                <th className="py-1.5">Result</th>
              </tr>
            </thead>
            <tbody>
              {adaptive_attack_eval.rows.map((r) => (
                <tr key={r.attack} className="border-b border-slate-800/50">
                  <td className="py-1.5 pr-4 text-slate-300 mono">{r.attack}</td>
                  <td className="py-1.5 pr-4 text-slate-400 mono">{r.final_accuracy.toFixed(4)}</td>
                  <td className="py-1.5 pr-4 text-slate-400 mono">{r.rounds_flagged}/{r.total_rounds}</td>
                  <td className="py-1.5">
                    {r.evaded ? <Badge tone="danger">EVADED DETECTION</Badge> : <Badge tone="success">CAUGHT</Badge>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-slate-500 mt-3">
          This is the clearest evidence of the system's current security boundary: an attacker who
          disguises update magnitude while keeping direction poisoned evades the spectral filter
          entirely, and no cryptographic layer currently catches this class of attack.
        </p>
      </Card>

      <Card title="Spectral filter sensitivity (k) sweep" subtitle={`${spectral_fpr_study.raw_row_count} raw flag events across 5 seeds`}>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-slate-500 text-left border-b border-slate-800">
                <th className="py-1.5 pr-4">k (sensitivity)</th>
                <th className="py-1.5 pr-4">Total flag events</th>
                <th className="py-1.5 pr-4">True attacker flags</th>
                <th className="py-1.5">False-positive flags</th>
              </tr>
            </thead>
            <tbody>
              {spectral_fpr_study.rows.map((r) => (
                <tr key={r.k} className="border-b border-slate-800/50">
                  <td className="py-1.5 pr-4 text-slate-300 mono">{r.k}</td>
                  <td className="py-1.5 pr-4 text-slate-400 mono">{r.total_flag_events}</td>
                  <td className="py-1.5 pr-4 text-emerald-400 mono">{r.true_attacker_flags}</td>
                  <td className="py-1.5 text-rose-400 mono">{r.false_positive_flags}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-slate-500 mt-3">
          Lower k = more aggressive filtering = more true detections but also more false positives
          on honest, statistically-heterogeneous clients — the classic threshold trade-off.
        </p>
      </Card>
    </div>
  )
}
