import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { Button, Spinner } from '../components/ui'
import { PageHeader, Section, Analogy, Callout, NextStep, ErrorBox } from '../components/story'
import { usePaperSummary, pct } from '../lib/data'

const PROBLEMS = [
  {
    icon: '🕵️',
    title: 'The data stays private',
    body: 'Hospitals and banks can’t share raw records. Each one trains on its own data and sends back only “lesson notes” (a model update), so the coordinator never sees what produced them.',
  },
  {
    icon: '☠️',
    title: 'One partner can sabotage everyone',
    body: 'A rogue partner can send poisoned notes, for example teaching the AI that a “3” is a “7”, and shout them 50× louder than everyone else to take over the shared model.',
  },
  {
    icon: '🐢',
    title: 'Full proofs are slow',
    body: 'A cryptographic proof that the training was done honestly took 23 seconds for a tiny 8-4-2 network in our benchmark. That is too slow to require for every update.',
  },
]

const STAGES = [
  {
    id: 'train',
    n: 1,
    title: 'Local training',
    short: 'Each partner studies its own private data',
    color: 'slate',
    tech: 'FederatedClient.train()',
    moat: 'The data never leaves the hospital or bank, so the coordinator is blind: it only ever sees the resulting update.',
    solution: 'Every partner also locks a security deposit on the blockchain before it may join (Tier 3), so it has something to lose.',
    link: null,
  },
  {
    id: 'tier1',
    n: 2,
    title: 'Receipt check',
    short: 'Fast check that real math was done',
    color: 'sky',
    tech: 'Tier 1 · Tensor-SumCheck (+ Groth16 zk-SNARK escalation)',
    moat: 'Full cryptographic proofs are too slow for every update. A cheaper check is easy to fool: a partner can claim any complexity it likes and pass made-up numbers (the “rank loophole”).',
    solution: 'A fast structural check runs in milliseconds with no trusted setup, and it locks the allowed complexity to the number of samples the partner declared. Suspicious cases can be escalated to the full zk-SNARK proof.',
    link: '/receipt-check',
  },
  {
    id: 'tier2',
    n: 3,
    title: 'Peer filter',
    short: 'Compares everyone to catch the odd one out',
    color: 'violet',
    tech: 'Tier 2 · Distribution-Whitened SVD (DW-SVD), median/MAD threshold',
    moat: 'A perfect math proof can’t catch poisoned data (the math was honest, the labels were lies). Ordinary outlier filters also wrongly flag 35.6% of honest partners with unusual data, and a 50× attacker can stretch the average so it looks normal.',
    solution: 'Uses the median as a yardstick, which one loud outlier can’t move, plus a “diversity discount” for partners whose data is naturally different. That cuts false alarms to 7.5% in our 175-run benchmark.',
    link: '/peer-filter',
  },
  {
    id: 'tier3',
    n: 4,
    title: 'Blockchain judge',
    short: 'Public record, penalties, tamper-proof history',
    color: 'emerald',
    tech: 'Tier 3 · FedVerifyJudge + Groth16Verifier on an EVM + BMLP lineage',
    moat: 'If the coordinator keeps the records, nobody can check it, and a cheater pays no price.',
    solution: 'Proofs are checked inside a smart contract, deposits of proven cheaters can be confiscated, and every model version is chained by hash, so editing history breaks every link after it.',
    link: '/blockchain-judge',
  },
  {
    id: 'audit',
    n: 5,
    title: 'Safety inspector',
    short: 'Checks the compiled contract still has its locks',
    color: 'amber',
    tech: 'Optimizer-differential gate-dominance checking + mutation testing',
    moat: 'Source code can look safe while the compiled machine code is not. An optimizing compiler could, in principle, drop or reorder a security check.',
    solution: 'Inspects the compiled bytecode itself, with the optimizer off and on, and proves every path to a “save” passes the security gate. It then deletes the gate on purpose to show that the inspector catches it.',
    link: '/safety-audit',
  },
]

const COLOR = {
  slate: 'border-slate-600 bg-slate-500/10 text-slate-200',
  sky: 'border-sky-500/60 bg-sky-500/10 text-sky-200',
  violet: 'border-violet-500/60 bg-violet-500/10 text-violet-200',
  emerald: 'border-emerald-500/60 bg-emerald-500/10 text-emerald-200',
  amber: 'border-amber-500/60 bg-amber-500/10 text-amber-200',
}

function FlowMap({ selected, onSelect }) {
  const box = (s) => (
    <button
      key={s.id}
      onClick={() => onSelect(s.id)}
      className={`relative w-full text-left rounded-xl border-2 p-4 transition-all ${COLOR[s.color]} ${
        selected === s.id ? 'ring-2 ring-white/40 scale-[1.03]' : 'opacity-80 hover:opacity-100'
      }`}
    >
      <div className="text-[10px] font-semibold uppercase tracking-wider opacity-70">Step {s.n}</div>
      <div className="font-semibold text-base leading-tight mt-0.5">{s.title}</div>
      <div className="text-xs opacity-80 mt-1 leading-snug">{s.short}</div>
    </button>
  )
  const arrow = <div className="hidden md:flex items-center justify-center text-slate-500 text-2xl">→</div>
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 md:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr_auto_1fr] gap-2 items-stretch">
        {STAGES.flatMap((s, i) => (i === 0 ? [box(s)] : [<div key={`a${i}`}>{arrow}</div>, box(s)]))}
      </div>
      <div className="grid grid-cols-1 md:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr_auto_1fr] gap-2 text-[11px] text-slate-500">
        <div />
        <div />
        <div className="text-center">↳ if suspicious: full zk-SNARK proof</div>
        <div />
        <div className="text-center">↳ drops outliers before averaging</div>
        <div />
        <div className="text-center">↳ cheater’s deposit confiscated</div>
        <div />
        <div />
      </div>
    </div>
  )
}

function Spotlight({ stage }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-6 space-y-4">
      <div>
        <div className="text-xs text-slate-500">Step {stage.n} spotlight</div>
        <div className="text-xl font-semibold text-slate-100">{stage.title}</div>
        <div className="text-[11px] mono text-slate-500 mt-0.5">{stage.tech}</div>
      </div>
      <div className="grid md:grid-cols-2 gap-4">
        <div className="rounded-lg bg-rose-500/[0.06] border border-rose-500/20 p-4">
          <div className="text-xs font-semibold text-rose-300 mb-1">The problem it solves</div>
          <p className="text-sm text-slate-300 leading-relaxed">{stage.moat}</p>
        </div>
        <div className="rounded-lg bg-emerald-500/[0.06] border border-emerald-500/20 p-4">
          <div className="text-xs font-semibold text-emerald-300 mb-1">What FedVerify does</div>
          <p className="text-sm text-slate-300 leading-relaxed">{stage.solution}</p>
        </div>
      </div>
      {stage.link && (
        <Link to={stage.link} className="inline-block text-sm text-indigo-300 hover:text-indigo-200">
          Try this stage live →
        </Link>
      )}
    </div>
  )
}

function SamplingAudit({ audit }) {
  const clients = Object.entries(audit.clients)
  const rankChecks = clients.reduce((total, [, c]) => total + c.rank_matrices_checked, 0)
  const fullRankChecks = clients.reduce((total, [, c]) => total + c.full_rank_matrices, 0)

  return (
    <div className="mt-3 space-y-2 border-t border-slate-800 pt-3 text-xs">
      <div className="font-semibold text-slate-200">Proof of Sampling</div>
      <div className="text-slate-400">{rankChecks} matrix rank checks{fullRankChecks > 0 && ` / ${fullRankChecks} for a full scan`}</div>
      {clients.map(([id, c]) => (
        <div key={id} className="space-y-0.5">
          <div className="flex flex-wrap justify-between gap-x-2">
            <span className="text-slate-300">Hospital {id}</span>
            <span className={c.eligible_for_reduced_audit ? 'text-emerald-400' : 'text-slate-400'}>
              {c.status === 'rejected' ? 'Proof rejected' : c.status === 'spectral_flag' ? 'Spectral flag'
                : c.status === 'limited_evidence' ? 'Limited evidence' : c.eligible_for_reduced_audit ? 'Eligible for reduced audit'
                  : `${c.clean_rounds}/${audit.clean_rounds_required} clean rounds`}
            </span>
          </div>
          <div className="text-slate-500">
            {c.status === 'rejected' ? c.reason.toLowerCase().replaceAll('_', ' ') : (
              <>
                {c.audit_mode === 'sampled' ? 'Sampled rank checks' : c.audit_mode === 'random_full' ? 'Random full rank audit' : 'Full rank audit'}
                {' · '}{c.proofs_verified} proofs verified across {c.challenged_steps.length} challenged steps
              </>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}

/** One round of the 5-hospital run: who was kept, who was dropped. */
function RoundCard({ r, active }) {
  const scores = Object.entries(r.tier2_scores_by_client || {}).map(([id, s]) => ({ id: Number(id), s }))
  const maxLog = Math.log10(Math.max(...scores.map((x) => x.s), r.tier2_threshold || 1, 1) + 1)
  const width = (v) => `${Math.max(2, (Math.log10(v + 1) / maxLog) * 100)}%`
  const thresholdPos = r.tier2_threshold ? width(r.tier2_threshold) : null
  const attackOn = r.attack_active ?? r.round >= 5
  const mal = r.malicious_client_id ?? r.malicious_id

  return (
    <div className={`rounded-xl border p-4 transition-all ${active ? 'border-indigo-500/60 bg-[#141b2e]' : 'border-slate-800 bg-[#111726]'}`}>
      <div className="flex items-baseline justify-between mb-3">
        <div className="font-semibold text-slate-100">Round {r.round}</div>
        <div className="text-sm mono text-slate-300">accuracy {pct(r.accuracy)}</div>
      </div>
      <div className={`text-xs mb-3 ${attackOn ? 'text-rose-300' : 'text-slate-500'}`}>
        {attackOn
          ? `Hospital ${mal} attacks: teaches “3 is 7”, shouted 50× louder`
          : `Hospital ${mal} is a sleeper: behaving honestly for now`}
      </div>
      <div className="space-y-1.5">
        {scores.map(({ id, s }) => {
          const flagged = (r.tier2_flagged_ids || r.spectral_flagged_ids || []).includes(id)
          const isMal = id === mal
          return (
            <div key={id} className="flex items-center gap-2 text-xs">
              <div className="w-20 shrink-0 text-slate-400">
                Hospital {id}
                {isMal && attackOn ? ' ☠️' : ''}
              </div>
              <div className="relative flex-1 h-3 rounded bg-slate-800/70">
                <div
                  className={`h-3 rounded ${flagged ? (isMal && attackOn ? 'bg-rose-500' : 'bg-amber-500') : 'bg-emerald-500/70'}`}
                  style={{ width: width(s) }}
                />
                {thresholdPos && (
                  <div className="absolute top-[-3px] bottom-[-3px] w-0.5 bg-white/70" style={{ left: thresholdPos }} />
                )}
              </div>
              <div className="w-16 text-right mono text-slate-400">{s.toFixed(s < 10 ? 2 : 0)}</div>
              <div className="w-20 text-right">
                {flagged ? (
                  <span className={isMal && attackOn ? 'text-rose-300' : 'text-amber-300'}>dropped</span>
                ) : (
                  <span className="text-emerald-400">kept</span>
                )}
              </div>
            </div>
          )
        })}
      </div>
      {r.tier2_threshold != null && (
        <div className="text-[11px] text-slate-500 mt-2">White line = cut-off ({r.tier2_threshold.toFixed(2)}). Bars use a log scale.</div>
      )}
      {r.proof_of_sampling && <SamplingAudit audit={r.proof_of_sampling} />}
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
    }, 1400)
  }

  const visible = telemetry.slice(0, shown)
  const falseAlarmRounds = telemetry.filter((t) => t.tier2_flagged_ids.some((id) => id !== t.malicious_client_id)).map((t) => t.round)

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <Button onClick={play}>▶ Replay the recorded run, round by round</Button>
        <span className="text-xs text-slate-500">5 hospitals · real handwriting data (FEMNIST) · from checkpoints/full_pipeline/run_telemetry.json</span>
      </div>
      <div className="flex items-center gap-1 text-sm mono text-slate-300 flex-wrap">
        {telemetry.map((t, i) => (
          <span key={t.round} className={i < shown ? 'text-slate-100' : 'text-slate-600'}>
            {pct(t.accuracy)}
            {i < telemetry.length - 1 && <span className="text-slate-600"> → </span>}
          </span>
        ))}
      </div>
      <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-3">
        {visible.map((r, i) => (
          <RoundCard key={r.round} r={r} active={i === visible.length - 1} />
        ))}
      </div>
      {shown >= telemetry.length && (
        <Callout tone="warning" title="What this run honestly shows">
          In round 5 the attacker (Hospital 4) woke up and scored {telemetry.at(-1).tier2_scores_by_client['4']?.toFixed(1)} against a
          cut-off of {telemetry.at(-1).tier2_threshold?.toFixed(2)}, so it was dropped before it could poison the model. But in rounds{' '}
          {falseAlarmRounds.join(', ')}, the filter also dropped <b>Hospital 0, which was honest</b>. Its handwriting data was simply
          unusual. That kind of false alarm is the trade-off Tier 2 is designed to reduce (see step 3), and it isn’t zero.
        </Callout>
      )}
    </div>
  )
}

function LiveRun() {
  const [status, setStatus] = useState('idle')
  const [sampling, setSampling] = useState(false)
  const [rows, setRows] = useState([])
  const [error, setError] = useState(null)
  const poll = useRef(null)
  useEffect(() => () => clearInterval(poll.current), [])

  async function start() {
    setStatus('running')
    setRows([])
    setError(null)
    try {
      const { job_id } = await api.pipelineRun({ proof_of_sampling: sampling })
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
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <Button variant="ghost" onClick={start} disabled={status === 'running'}>
          {status === 'running' ? <Spinner /> : '⚡ Run it live now'}
        </Button>
        <span className="text-xs text-slate-500">
          Re-trains all 5 rounds in the backend (takes a few minutes). Training is random, so numbers will differ a little from the
          recording.
        </span>
      </div>
      <label className="flex w-fit items-center gap-2 text-sm text-slate-300">
        <input type="checkbox" checked={sampling} disabled={status === 'running'} onChange={(e) => setSampling(e.target.checked)} />
        Use Proof of Sampling
      </label>
      {sampling && (
        <p className="text-xs text-slate-400">
          After two clean rounds, a hospital can receive fewer rank checks and proof requests. Every update is replayed,
          and random full rank audits continue. A clean history measures observed checks and can miss poisoning.
        </p>
      )}
      {status === 'running' && lastMsg && <div className="text-sm text-slate-400">{lastMsg}…</div>}
      {rounds.length > 0 && (
        <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-3">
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
        <Callout tone="success" title="Live run finished">
          Final accuracy {pct(done.final_accuracy)} · {done.lineage_length} model versions chained on the ledger · {done.audit_entries}{' '}
          contract audit entries.
        </Callout>
      )}
      <ErrorBox error={error} />
    </div>
  )
}

export default function BigPicture() {
  const [selected, setSelected] = useState('tier2')
  const { data, error } = usePaperSummary()
  const stage = STAGES.find((s) => s.id === selected)

  return (
    <div className="space-y-12">
      <PageHeader step="Step 1 of 5 · The big picture" title="How hospitals and banks can train one AI together, without trusting each other">
        FedVerify lets many organisations improve a shared AI model while each keeps its data private. Every update passes three
        independent checks before it’s allowed to change the shared model.
      </PageHeader>

      <Section title="The problem">
        <div className="grid md:grid-cols-3 gap-4">
          {PROBLEMS.map((p) => (
            <div key={p.title} className="rounded-xl border border-slate-800 bg-[#111726] p-5">
              <div className="text-2xl">{p.icon}</div>
              <div className="font-semibold text-slate-100 mt-2">{p.title}</div>
              <p className="text-sm text-slate-400 mt-1 leading-relaxed">{p.body}</p>
            </div>
          ))}
        </div>
      </Section>

      <Section title="The journey of one update" tech="Click any step to see what it protects against">
        <FlowMap selected={selected} onSelect={setSelected} />
        <Spotlight stage={stage} />
      </Section>

      <Analogy>
        Think of a study group. <b>Tier 1</b> checks each person’s receipt: did you actually do the homework, or invent the answers?{' '}
        <b>Tier 2</b> compares everyone’s notes: even if your arithmetic is right, are you quietly teaching the group something false?
        It does this without accusing the student whose notes just look different. <b>Tier 3</b> is a public notary that nobody can
        bribe: it records every version and takes the deposit of anyone caught cheating.
      </Analogy>

      <Section title="Watch a real 5-round run" tech="4 honest hospitals + 1 sleeper attacker that activates in round 5 (targeted 3→7, 50× scaled)">
        {data?.pipeline_telemetry ? (
          <RecordedRun telemetry={data.pipeline_telemetry} />
        ) : error ? (
          <ErrorBox error={error} />
        ) : (
          <div className="text-sm text-slate-500 flex items-center gap-2">
            <Spinner /> Loading recorded run…
          </div>
        )}
        <div className="pt-4">
          <LiveRun />
        </div>
      </Section>

      <NextStep to="/receipt-check" label="Step 2: The receipt check">
        How do we know an update came from real training, in milliseconds?
      </NextStep>
    </div>
  )
}
