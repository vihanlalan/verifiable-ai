import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { Badge, Button, Card, Spinner, Stat } from '../components/ui'

function formatIds(ids) {
  if (!ids || ids.length === 0) return '[]'
  return `[${ids.join(', ')}]`
}

const PIPELINE_STEPS = [
  {
    phase: 1,
    title: 'FEMNIST client setup',
    detail: 'Loads the real FEMNIST partitioner, builds the client pool, and prepares the global MLP model.',
    artifact: 'fedverify.data.femnist + MLPModel',
  },
  {
    phase: 2,
    title: 'ZK + spectral defense stack',
    detail: 'Constructs ZKVerificationFilter over SpectralFilter so forged proofs are rejected before aggregation.',
    artifact: 'ZKVerificationFilter -> SpectralFilter -> FedAvg',
  },
  {
    phase: 3,
    title: 'Federated training rounds',
    detail: 'Runs each client locally, verifies proofs, filters outliers, and aggregates the surviving updates.',
    artifact: 'client.train() + server._run_round()',
  },
  {
    phase: 4,
    title: 'BMLP lineage commit',
    detail: 'Commits every global model round into the blockchain lineage bridge with Merkle chaining.',
    artifact: 'BlockchainBridge.commit_model()',
  },
  {
    phase: 5,
    title: 'Traceability audit',
    detail: 'Runs the compiler/security audit on Verifier.sol and exports the traceability JSON output.',
    artifact: 'TraceabilityAuditor + traceability_audit.json',
  },
]

function phaseStatus(step, rows, status) {
  if (status === 'error') return 'danger'
  if (status === 'done' && step.phase === 5) return 'success'
  if (rows.some((row) => row.phase === step.phase)) return 'success'
  if (status === 'running' && rows.length === 0 && step.phase === 1) return 'info'
  return 'neutral'
}

export default function Pipeline() {
  const [jobId, setJobId] = useState(null)
  const [rows, setRows] = useState([])
  const [status, setStatus] = useState('idle')
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const pollRef = useRef(null)

  useEffect(() => () => clearInterval(pollRef.current), [])

  const latest = rows[rows.length - 1]

  const phaseCounts = useMemo(() => {
    return rows.reduce(
      (acc, row) => {
        if (row.phase != null) acc[row.phase] = (acc[row.phase] || 0) + 1
        return acc
      },
      {},
    )
  }, [rows])

  async function runPipeline() {
    setStatus('running')
    setRows([])
    setResult(null)
    setError(null)
    let submittedJobId = null
    try {
      const response = await api.pipelineRun({})
      submittedJobId = response.job_id
      setJobId(submittedJobId)
    } catch (e) {
      setStatus('error')
      setError(String(e))
      return
    }

    pollRef.current = setInterval(async () => {
      try {
        const job = await api.pipelineJob(submittedJobId)
        setRows(job.rows || [])
        if (job.status === 'done') {
          setStatus('done')
          setResult(job.result)
          clearInterval(pollRef.current)
        } else if (job.status === 'error') {
          setStatus('error')
          setError(job.error)
          clearInterval(pollRef.current)
        }
      } catch (e) {
        setStatus('error')
        setError(String(e))
        clearInterval(pollRef.current)
      }
    }, 1500)
  }

  return (
    <div className="space-y-6">
      <div className="space-y-4">
        <h1 className="text-2xl font-semibold text-slate-100">Full Pipeline</h1>
        <p className="text-slate-400 mt-2 max-w-3xl">
          This is the single button-backed demo view for your presentation. One click launches the real backend job that loads FEMNIST, verifies ZK proofs, filters suspicious updates, commits lineage, and runs the compiler traceability audit.
        </p>
        <div className="flex flex-wrap gap-2 text-xs text-slate-500">
          <Badge tone="neutral">Real backend job</Badge>
          <Badge tone="neutral">Live progress stream</Badge>
          <Badge tone="neutral">Per-round rejection tracking</Badge>
          <Badge tone="neutral">Audit artifacts exported</Badge>
        </div>
      </div>

      <Card title="Run the full pipeline" subtitle="The button below starts the same backend flow used by the implementation, not a mock">
        <div className="flex flex-wrap items-center gap-3">
          <Button onClick={runPipeline} disabled={status === 'running'} className="px-5 py-2.5 text-sm">
            {status === 'running' ? <Spinner /> : 'Run full pipeline demo'}
          </Button>
          {jobId && <Badge tone="info">Job {jobId.slice(0, 8)}</Badge>}
          <Badge tone={status === 'error' ? 'danger' : status === 'done' ? 'success' : 'neutral'}>
            {status.toUpperCase()}
          </Badge>
        </div>
        {status === 'running' && (
          <p className="text-xs text-slate-500 mt-3">
            Streaming progress updates from the backend job. Each round is appended after the ZK verifier, spectral filter, and BMLP commit finish.
          </p>
        )}
      </Card>

      <Card title="What runs when you click the button" subtitle="Useful for narrating the implementation to professors">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {PIPELINE_STEPS.map((step) => (
            <div key={step.phase} className="rounded-lg border border-slate-800 bg-slate-950/40 p-4">
              <div className="flex items-start justify-between gap-3 mb-2">
                <div>
                  <div className="text-[11px] text-slate-500 uppercase tracking-wide">Phase {step.phase}</div>
                  <div className="text-sm font-semibold text-slate-100 mt-0.5">{step.title}</div>
                </div>
                <Badge tone={phaseStatus(step, rows, status)}>
                  {phaseStatus(step, rows, status).toUpperCase()}
                </Badge>
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">{step.detail}</p>
              <div className="mt-3 text-[11px] text-slate-500 mono">{step.artifact}</div>
            </div>
          ))}
        </div>
      </Card>

      {(latest || result) && (
        <Card title="Live summary" subtitle="Latest progress from the running job">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <Stat label="Latest accuracy" value={latest?.accuracy != null ? latest.accuracy.toFixed(4) : result?.final_accuracy?.toFixed?.(4) ?? '—'} />
            <Stat label="Latest loss" value={latest?.loss != null ? latest.loss.toFixed(4) : '—'} />
            <Stat label="ZK rejections" value={latest?.zkp_rejected_ids?.length ?? result?.bridge_stats?.total_rejections ?? '—'} />
            <Stat label="BMLP commits" value={latest?.lineage_length ?? result?.bridge_stats?.lineage_length ?? '—'} />
          </div>
          {latest?.zkp_rejected_ids && (
            <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-3 text-xs text-slate-400">
              <div>
                <span className="text-slate-500">ZK rejected IDs:</span> {formatIds(latest.zkp_rejected_ids)}
              </div>
              <div>
                <span className="text-slate-500">Spectral flagged IDs:</span> {formatIds(latest.spectral_flagged_ids)}
              </div>
            </div>
          )}
        </Card>
      )}

      {rows.length > 0 && (
        <Card title="Streaming rows" subtitle="Phase 3 and 4 events are appended after each federated round">
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-slate-500 text-left border-b border-slate-800">
                  <th className="py-1.5 pr-4">Phase</th>
                  <th className="py-1.5 pr-4">Stage</th>
                  <th className="py-1.5 pr-4">Round</th>
                  <th className="py-1.5 pr-4">Accuracy</th>
                  <th className="py-1.5 pr-4">Loss</th>
                  <th className="py-1.5 pr-4">ZK rejected</th>
                  <th className="py-1.5 pr-4">Spectral flagged</th>
                  <th className="py-1.5">Notes</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row, index) => (
                  <tr key={`${row.phase}-${row.stage}-${row.round ?? index}`} className="border-b border-slate-800/50">
                    <td className="py-1.5 pr-4 text-slate-300">{row.phase}</td>
                    <td className="py-1.5 pr-4 text-slate-400">{row.stage}</td>
                    <td className="py-1.5 pr-4 text-slate-400">{row.round ?? '—'}</td>
                    <td className="py-1.5 pr-4 text-slate-400">{row.accuracy != null ? row.accuracy.toFixed(4) : '—'}</td>
                    <td className="py-1.5 pr-4 text-slate-400">{row.loss != null ? row.loss.toFixed(4) : '—'}</td>
                    <td className="py-1.5 pr-4 text-slate-400 mono">{formatIds(row.zkp_rejected_ids)}</td>
                    <td className="py-1.5 pr-4 text-slate-400 mono">{formatIds(row.spectral_flagged_ids)}</td>
                    <td className="py-1.5 text-slate-500">{row.message || row.bmlp_commit_hash?.slice(0, 16) || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {result && !error && (
        <Card title="Final summary">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <Stat label="Final accuracy" value={result.final_accuracy?.toFixed?.(4) ?? '—'} />
            <Stat label="Best accuracy" value={result.best_accuracy?.toFixed?.(4) ?? '—'} />
            <Stat label="Audit entries" value={result.traceability_summary?.entries ?? '—'} />
            <Stat label="Integrity" value={result.traceability_summary?.integrity_ok ? 'OK' : 'BROKEN'} />
          </div>
          <div className="mt-4 text-xs text-slate-500">
            Phase counts in stream: {Object.entries(phaseCounts).map(([phase, count]) => `P${phase}:${count}`).join('  ')}
          </div>
        </Card>
      )}

      {error && (
        <Card title="Job failed" className="border-rose-800">
          <pre className="text-xs text-rose-400 whitespace-pre-wrap">{error}</pre>
        </Card>
      )}
    </div>
  )
}