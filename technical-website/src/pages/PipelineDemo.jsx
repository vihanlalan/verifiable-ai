import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { PlayIcon } from '../components/Icons'
import { Analogy, Callout, ErrorBox, NextStep, PageHeader, Section } from '../components/story'
import { Button, DisclosurePanel, Spinner, Tag } from '../components/ui'
import { pct, usePaperSummary } from '../lib/data'

function RoundCard({ r, active }) {
  const scores = Object.entries(r.tier2_scores_by_client || {}).map(([id, s]) => ({ id: Number(id), s }))
  const maxLog = Math.log10(Math.max(...scores.map((x) => x.s), r.tier2_threshold || 1, 1) + 1)
  const width = (v) => `${Math.max(3, (Math.log10(v + 1) / maxLog) * 100)}%`
  const thresholdPos = r.tier2_threshold ? width(r.tier2_threshold) : null
  const attackOn = r.attack_active ?? r.round >= 5
  const mal = r.malicious_client_id ?? r.malicious_id

  return (
    <div
      className={`border rounded-md p-4 transition-colors ${
        active ? 'border-[#244C3B] bg-[#F7F4EC] ring-1 ring-[#244C3B]/30' : 'border-[#C2B69A] bg-[#F7F4EC]'
      }`}
    >
      <div className="flex items-baseline justify-between mb-2">
        <div className="font-bold text-[#292F2A]">Round {r.round}</div>
        <div className="text-xs font-semibold mono text-[#244C3B]">accuracy {pct(r.accuracy, 2)}</div>
      </div>

      <div className={`text-xs mb-3 font-medium ${attackOn ? 'text-[#A8382B]' : 'text-[#5A625B]'}`}>
        {attackOn
          ? `Partner ${mal} attacks: flips "3" → "7", scaled 50×`
          : `Partner ${mal} is a sleeper: behaving honestly`}
      </div>

      <div className="space-y-2">
        {scores.map(({ id, s }) => {
          const flagged = (r.tier2_flagged_ids || r.spectral_flagged_ids || []).includes(id)
          const isMal = id === mal
          const barColor = flagged ? (isMal && attackOn ? 'bg-[#A8382B]' : 'bg-[#B69A59]') : 'bg-[#244C3B]'
          return (
            <div key={id} className="flex items-center gap-2 text-xs">
              <div className="w-24 shrink-0 text-[#292F2A] font-medium">
                Hospital {id}
                {isMal && attackOn ? ' (att.)' : ''}
              </div>
              <div className="relative flex-1 h-3 rounded bg-[#E9DFC9]">
                <div className={`h-3 rounded ${barColor}`} style={{ width: width(s) }} />
                {thresholdPos && (
                  <div
                    className="absolute -top-1 -bottom-1 w-0.5 bg-[#292F2A]"
                    style={{ left: thresholdPos }}
                    title={`Threshold ${r.tier2_threshold?.toFixed(2)}`}
                  />
                )}
              </div>
              <div className="w-12 text-right mono text-[#5A625B]">{s.toFixed(s < 10 ? 2 : 0)}</div>
              <div className="w-16 text-right font-semibold">
                {flagged ? (
                  <span className={isMal && attackOn ? 'text-[#A8382B]' : 'text-[#8A5612]'}>dropped</span>
                ) : (
                  <span className="text-[#1E6B4B]">kept</span>
                )}
              </div>
            </div>
          )
        })}
      </div>

      {r.tier2_threshold != null && (
        <div className="text-[11px] text-[#5A625B] mt-3 pt-2 border-t border-[#D9D0BA]">
          Vertical marker = cut-off (<span className="mono">{r.tier2_threshold.toFixed(2)}</span>). Log scale.
        </div>
      )}
    </div>
  )
}

function RecordedRun({ telemetry }) {
  const [shown, setShown] = useState(telemetry.length)
  const timer = useRef(null)
  useEffect(() => () => clearInterval(timer.current), [])

  function play() {
    clearInterval(timer.current)
    setShown(0)
    let i = 0
    timer.current = setInterval(() => {
      i += 1
      setShown(i)
      if (i >= telemetry.length) clearInterval(timer.current)
    }, 1100)
  }

  const visible = telemetry.slice(0, shown)
  const falseAlarmRounds = telemetry
    .filter((t) => t.tier2_flagged_ids.some((id) => id !== t.malicious_client_id))
    .map((t) => t.round)

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <Button onClick={play}>
            <PlayIcon className="w-4 h-4" />
            Replay recorded run round-by-round
          </Button>
          <Tag tone="neutral">Recorded · checkpoints/full_pipeline/run_telemetry.json</Tag>
        </div>
        <div className="text-xs text-[#5A625B]">5 hospitals · real LEAF-style FEMNIST writer partitions</div>
      </div>

      <div className="flex items-center gap-1.5 text-sm mono text-[#5A625B] flex-wrap bg-[#EFE8D6]/60 border border-[#D9D0BA] rounded px-4 py-2.5">
        <span className="font-sans text-xs font-semibold uppercase tracking-wider text-[#244C3B] mr-2">Accuracy trajectory:</span>
        {telemetry.map((t, i) => (
          <span key={t.round} className={i < shown ? 'text-[#292F2A] font-semibold' : 'text-[#C2B69A]'}>
            {pct(t.accuracy, 2)}
            {i < telemetry.length - 1 && <span className="text-[#5A625B] mx-1">→</span>}
          </span>
        ))}
      </div>

      <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-4">
        {visible.map((r, i) => (
          <RoundCard key={r.round} r={r} active={i === visible.length - 1} />
        ))}
      </div>

      {shown >= telemetry.length && (
        <Callout tone="warning" title="What this run honestly shows">
          In Round 5, Hospital 4 woke up and scored{' '}
          <strong className="mono">{telemetry.at(-1).tier2_scores_by_client['4']?.toFixed(2)}</strong> against a cut-off of{' '}
          <strong className="mono">{telemetry.at(-1).tier2_threshold?.toFixed(2)}</strong>, so it was dropped before poisoning the shared
          model (ending at <strong className="mono">{pct(telemetry.at(-1).accuracy, 2)}</strong>). However, in rounds{' '}
          <strong>{falseAlarmRounds.join(', ')}</strong>, the filter falsely flagged <strong>Hospital 0 (an honest participant)</strong> because
          its local handwriting style was naturally distinct. Reducing false positives without weakening attack detection is the central
          trade-off in Tier 2.
        </Callout>
      )}
    </div>
  )
}

function LivePipelineRun() {
  const [status, setStatus] = useState('idle')
  const [rows, setRows] = useState([])
  const [error, setError] = useState(null)
  const poll = useRef(null)
  useEffect(() => () => clearInterval(poll.current), [])

  async function start() {
    setStatus('running')
    setRows([])
    setError(null)
    try {
      const { job_id } = await api.pipelineRun({})
      poll.current = setInterval(async () => {
        try {
          const j = await api.pipelineJob(job_id)
          setRows(j.rows || [])
          if (j.status === 'done' || j.status === 'error') {
            clearInterval(poll.current)
            setStatus(j.status)
            if (j.error) setError(j.error)
          }
        } catch (e) {
          clearInterval(poll.current)
          setStatus('error')
          setError(e)
        }
      }, 2000)
    } catch (e) {
      setStatus('error')
      setError(e)
    }
  }

  const rounds = rows.filter((r) => r.stage === 'round')
  const lastMsg = [...rows].reverse().find((r) => r.message)?.message
  const done = rows.find((r) => r.stage === 'complete')

  return (
    <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-bold text-[#292F2A]">Optional: Re-run the full 5-round pipeline live</h3>
          <p className="text-xs text-[#5A625B] mt-0.5">
            Trains 5 rounds of PyTorch MLP on CPU (~3–4 minutes) and writes outputs to <span className="mono">checkpoints/api_pipeline_live/</span>{' '}
            without overwriting the recorded run.
          </p>
        </div>
        <Button variant="secondary" onClick={start} disabled={status === 'running'}>
          {status === 'running' ? <Spinner /> : <PlayIcon className="w-4 h-4" />}
          {status === 'running' ? 'Running live pipeline…' : 'Start live 5-round run'}
        </Button>
      </div>

      {status === 'running' && lastMsg && <div className="text-sm text-[#244C3B] font-medium">{lastMsg}…</div>}

      {rounds.length > 0 && (
        <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-4">
          {rounds.map((r, i) => (
            <RoundCard
              key={r.round}
              active={i === rounds.length - 1}
              r={{ ...r, tier2_flagged_ids: r.spectral_flagged_ids, malicious_client_id: r.malicious_id }}
            />
          ))}
        </div>
      )}

      {done && (
        <Callout tone="success" title="Live pipeline run complete">
          Final accuracy <strong className="mono">{pct(done.final_accuracy, 2)}</strong> · {done.lineage_length} model versions chained on the
          ledger · {done.audit_entries} contract traceability audit entries verified.
        </Callout>
      )}
      <ErrorBox error={error} />
    </div>
  )
}

export default function PipelineDemo() {
  const { data, error } = usePaperSummary()

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 space-y-12">
      <PageHeader
        eyebrow="Demo Lab 01 · End-to-End Pipeline"
        title="Five hospitals, five rounds, one sleeper attacker"
        tech="FederatedServer · ZKVerificationFilter · SpectralFilter (DW-SVD) · BMLP · Verifier.sol"
      >
        Four hospitals train honestly while a fifth partner (Hospital 4) behaves normally for four rounds—then switches to a 50×-scaled
        targeted 3→7 poisoning attack in Round 5.
      </PageHeader>

      <Analogy title="What you are watching">
        Each bar shows how suspicious a hospital’s update looks compared to its peers in that round. Any bar crossing the vertical cut-off line
        is excluded before the shared model is updated.
      </Analogy>

      <Section title="Recorded 5-round pipeline telemetry">
        {data?.pipeline_telemetry ? (
          <RecordedRun telemetry={data.pipeline_telemetry} />
        ) : error ? (
          <ErrorBox error={error} />
        ) : (
          <div className="flex items-center gap-2 text-sm text-[#5A625B]">
            <Spinner /> Loading recorded telemetry…
          </div>
        )}
      </Section>

      <LivePipelineRun />

      <DisclosurePanel title="Technical breakdown: what runs inside each round">
        <p>
          In <span className="mono text-xs">backend/routers/pipeline.py</span>, five <span className="mono text-xs">FederatedClient</span>{' '}
          instances (with client 4 as <span className="mono text-xs">MaliciousClient</span> activating at round 5) train a 784→128→10 PyTorch{' '}
          <span className="mono text-xs">MLPModel</span>. Updates pass through <span className="mono text-xs">ZKVerificationFilter</span> and{' '}
          <span className="mono text-xs">SpectralFilter</span> (DW-SVD), emit a SHA-256 certificate, commit a BMLP hash-chained record, and end
          with <span className="mono text-xs">run_traceability_audit()</span> checking 51/51 entries on <span className="mono text-xs">Verifier.sol</span>.
        </p>
      </DisclosurePanel>

      <NextStep to="/receipt-check" label="Lab 02: Tier 1 Receipt Check">
        Test how Tensor-SumCheck catches fake math in milliseconds—and why label poisoning still requires Tier 2.
      </NextStep>
    </div>
  )
}
