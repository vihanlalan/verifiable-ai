import { useEffect, useRef, useState } from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import { api } from '../api'
import { Card, Button, Badge, Stat, Spinner, Field, selectClass, inputClass } from '../components/ui'

const AGG_LABELS = {
  plain_fedavg: 'Plain FedAvg (no defense)',
  spectral: 'SpectralFilter (SVD/MAD)',
  krum: 'Krum',
  trimmed_mean: 'Trimmed-Mean',
  bulyan: 'Bulyan',
}
const ATTACK_LABELS = {
  none: 'No attack',
  label_flip: 'Label-flip (unscaled)',
  label_flip_scaled: 'Label-flip + scaled update',
  norm_bounded: 'Norm-bounded poisoning (disguised magnitude)',
  adaptive_norm: 'Adaptive-norm evasion (tracks honest norm)',
}

export default function FlPlayground() {
  const [aggregator, setAggregator] = useState('spectral')
  const [attack, setAttack] = useState('label_flip_scaled')
  const [numClients, setNumClients] = useState(7)
  const [rounds, setRounds] = useState(6)
  const [maliciousId, setMaliciousId] = useState(4)
  const [job, setJob] = useState(null)
  const [rows, setRows] = useState([])
  const [status, setStatus] = useState('idle')
  const [result, setResult] = useState(null)
  const pollRef = useRef(null)

  useEffect(() => () => clearInterval(pollRef.current), [])

  async function run() {
    setStatus('running')
    setRows([])
    setResult(null)
    const { job_id } = await api.flRun({
      num_clients: Number(numClients),
      global_rounds: Number(rounds),
      local_epochs: 1,
      aggregator,
      attack,
      malicious_id: Number(maliciousId),
    })
    setJob(job_id)

    pollRef.current = setInterval(async () => {
      const j = await api.flJob(job_id)
      setRows(j.rows)
      if (j.status === 'done') {
        setStatus('done')
        setResult(j.result)
        clearInterval(pollRef.current)
      } else if (j.status === 'error') {
        setStatus('error')
        setResult({ error: j.error })
        clearInterval(pollRef.current)
      }
    }, 1500)
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">FL Defense Lab</h1>
        <p className="text-slate-400 mt-2 max-w-3xl">
          Runs a real multi-round FedAvg training loop over MNIST with Dirichlet-partitioned
          clients (fedverify.core.FederatedServer, unchanged from the experiment scripts) under a
          chosen Byzantine-robust aggregator and attack. Training happens live in the backend —
          this is the same code as run_baseline_comparison.py / run_adaptive_attack_eval.py, just
          driven interactively at a smaller scale.
        </p>
      </div>

      <Card title="Configuration">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-4">
          <Field label="Aggregator / defense">
            <select className={selectClass} value={aggregator} onChange={(e) => setAggregator(e.target.value)}>
              {Object.entries(AGG_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </Field>
          <Field label="Attack">
            <select className={selectClass} value={attack} onChange={(e) => setAttack(e.target.value)}>
              {Object.entries(ATTACK_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </Field>
          <Field label="Malicious client id">
            <input className={inputClass} type="number" min={0} value={maliciousId} onChange={(e) => setMaliciousId(e.target.value)} />
          </Field>
          <Field label="Number of clients">
            <input className={inputClass} type="number" min={4} max={15} value={numClients} onChange={(e) => setNumClients(e.target.value)} />
          </Field>
          <Field label="Global rounds">
            <input className={inputClass} type="number" min={1} max={15} value={rounds} onChange={(e) => setRounds(e.target.value)} />
          </Field>
        </div>
        <Button onClick={run} disabled={status === 'running'}>
          {status === 'running' ? <Spinner /> : 'Run federated training'}
        </Button>
        {status === 'running' && (
          <p className="text-xs text-slate-500 mt-3">
            Training live — MNIST partitioning, local training per client, and aggregation each round. This can take 30s-2min depending on rounds/clients.
          </p>
        )}
      </Card>

      {rows.length > 0 && (
        <Card title="Per-round accuracy" subtitle="Global model accuracy on held-out MNIST test set">
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={rows}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
              <XAxis dataKey="round" stroke="#64748b" fontSize={12} />
              <YAxis domain={[0, 1]} stroke="#64748b" fontSize={12} />
              <Tooltip contentStyle={{ background: '#111726', border: '1px solid #1f2937', fontSize: 12 }} />
              <Legend />
              <Line type="monotone" dataKey="accuracy" name="Accuracy" stroke="#818cf8" strokeWidth={2} dot={{ r: 3 }} />
            </LineChart>
          </ResponsiveContainer>

          {rows.some((r) => 'flagged_clients' in r) && (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-slate-500 text-left border-b border-slate-800">
                    <th className="py-1.5 pr-4">Round</th>
                    <th className="py-1.5 pr-4">Flagged clients</th>
                    <th className="py-1.5">Malicious client caught?</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.round} className="border-b border-slate-800/50">
                      <td className="py-1.5 pr-4 text-slate-300">{r.round}</td>
                      <td className="py-1.5 pr-4 text-slate-400 mono">{JSON.stringify(r.flagged_clients)}</td>
                      <td className="py-1.5">
                        {r.malicious_flagged ? <Badge tone="success">CAUGHT</Badge> : <Badge tone="danger">EVADED</Badge>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}

      {result && !result.error && (
        <Card title="Summary">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <Stat label="Final accuracy" value={result.final_accuracy?.toFixed(4)} />
            <Stat label="Aggregator" value={AGG_LABELS[result.aggregator]} />
            <Stat label="Attack" value={ATTACK_LABELS[result.attack]} />
            {result.calibrated_honest_norm != null && (
              <Stat label="Calibrated honest norm" value={result.calibrated_honest_norm.toFixed(3)} />
            )}
          </div>
        </Card>
      )}

      {result?.error && (
        <Card title="Job failed" className="border-rose-800">
          <pre className="text-xs text-rose-400 whitespace-pre-wrap">{result.error}</pre>
        </Card>
      )}
    </div>
  )
}
