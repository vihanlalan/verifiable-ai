import { useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LabelList } from 'recharts'
import { api } from '../api'
import { Button, Spinner } from '../components/ui'
import { PageHeader, Section, Analogy, Callout, BreakFix, NextStep, Verdict, ErrorBox } from '../components/story'
import { usePaperSummary, secs } from '../lib/data'

const SCENARIOS = [
  {
    id: 'honest',
    title: 'Honest partner',
    body: 'Trained normally on its real data.',
    icon: '🙂',
  },
  {
    id: 'forged',
    title: 'Fake-math cheater',
    body: 'Skipped training and submitted made-up numbers instead.',
    icon: '🎭',
  },
  {
    id: 'poisoned',
    title: 'Sneaky label poisoner',
    body: 'Changed its labels on purpose (lied about the answers), then did the math honestly.',
    icon: '🧪',
  },
]

function CheckPanel({ kind, result, running }) {
  const fast = kind === 'fast'
  return (
    <div className={`rounded-xl border p-5 space-y-4 ${fast ? 'border-sky-500/40 bg-sky-500/[0.04]' : 'border-violet-500/40 bg-violet-500/[0.04]'}`}>
      <div>
        <div className={`text-lg font-semibold ${fast ? 'text-sky-200' : 'text-violet-200'}`}>
          {fast ? '⚡ Fast check' : '🔒 Deep check'}
        </div>
        <div className="text-[11px] mono text-slate-500">{fast ? 'Tensor-SumCheck · this work' : 'Groth16 zk-SNARK · escalation path'}</div>
        <p className="text-sm text-slate-400 mt-2">
          {fast
            ? 'Checks that the update has the shape a real training step must have, on a realistic 64×32 layer.'
            : 'Re-checks every one of the 91,074 arithmetic steps of a training step, on a tiny 8→4→2 network (the circuit size we compiled).'}
        </p>
      </div>

      <dl className="grid grid-cols-2 gap-y-2 text-sm">
        <dt className="text-slate-500">Time to prove (live)</dt>
        <dd className="mono text-slate-100 text-right">{running ? <Spinner /> : secs(result?.prover_time_s)}</dd>
        <dt className="text-slate-500">Trusted setup needed</dt>
        <dd className="text-right text-slate-200">{fast ? 'No' : 'Yes'}</dd>
        <dt className="text-slate-500">Hides the data (zero-knowledge)</dt>
        <dd className="text-right text-slate-200">{fast ? 'No' : 'Yes'}</dd>
        {fast && result && (
          <>
            <dt className="text-slate-500">Declared samples → max complexity</dt>
            <dd className="mono text-right text-slate-200">{result.claimed_batch_size}</dd>
            <dt className="text-slate-500">Observed complexity (rank)</dt>
            <dd className={`mono text-right ${result.observed_rank > result.claimed_batch_size ? 'text-rose-300' : 'text-slate-200'}`}>
              {result.observed_rank}
            </dd>
          </>
        )}
      </dl>

      <div className="pt-1 border-t border-slate-800">
        <div className="pt-3">{running ? <span className="text-sm text-slate-500">Running…</span> : <Verdict ok={result?.accepted} okText="PASSED" />}</div>
        {result && !running && <p className="text-sm text-slate-300 mt-2 leading-relaxed">{result.reason}</p>}
      </div>
    </div>
  )
}

function LiveComparison() {
  const [scenario, setScenario] = useState('honest')
  const [runDeep, setRunDeep] = useState(true)
  const [result, setResult] = useState(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)

  async function run() {
    setRunning(true)
    setError(null)
    setResult(null)
    try {
      setResult(await api.snarkCompare({ scenario, run_groth16: runDeep }))
    } catch (e) {
      setError(e)
    } finally {
      setRunning(false)
    }
  }

  const ran = result?.scenario
  return (
    <div className="space-y-5">
      <div className="grid md:grid-cols-3 gap-3">
        {SCENARIOS.map((s) => (
          <button
            key={s.id}
            onClick={() => {
              setScenario(s.id)
              setResult(null)
            }}
            className={`text-left rounded-xl border-2 p-4 transition-colors ${
              scenario === s.id ? 'border-indigo-500 bg-indigo-500/10' : 'border-slate-800 bg-[#111726] hover:border-slate-600'
            }`}
          >
            <div className="text-2xl">{s.icon}</div>
            <div className="font-semibold text-slate-100 mt-1">{s.title}</div>
            <div className="text-sm text-slate-400 mt-0.5">{s.body}</div>
          </button>
        ))}
      </div>

      <div className="flex flex-wrap items-center gap-4">
        <Button onClick={run} disabled={running}>
          {running ? <Spinner /> : '▶ Run both checks live'}
        </Button>
        <label className="flex items-center gap-2 text-sm text-slate-400">
          <input type="checkbox" checked={runDeep} onChange={(e) => setRunDeep(e.target.checked)} />
          Include the deep check (takes roughly 5–25 seconds)
        </label>
      </div>

      <div className="grid md:grid-cols-2 gap-4">
        <CheckPanel kind="fast" result={result?.fast} running={running} />
        <CheckPanel kind="deep" result={result?.deep} running={running && runDeep} />
      </div>

      <ErrorBox error={error} />

      {ran === 'poisoned' && result?.fast?.accepted && (
        <Callout tone="warning" title="Both checks passed the poisoner, and that is the correct result">
          The math really was done honestly. The partner just fed in false labels. A proof of correct computation can’t tell you
          whether the data was truthful. That’s why every update also goes through <b>Tier 2, the peer filter</b>, which looks at
          what the update does rather than how it was computed.
        </Callout>
      )}
      {ran === 'forged' && result?.fast && !result.fast.accepted && (
        <Callout tone="success" title="Made-up numbers don’t survive">
          A real training step over {result.fast.claimed_batch_size} examples can only produce an update of “complexity”{' '}
          {result.fast.claimed_batch_size} or less. The invented update had complexity {result.fast.observed_rank}, so the fast check
          rejected it.{result.deep && !result.deep.accepted && ' The deep check could not even build a proof for the forged weights.'}
        </Callout>
      )}
    </div>
  )
}

function ScalingChart({ bench }) {
  const rows = bench.part_b_scaling_sweep.map((r) => ({ label: r.label.replace('~', ''), t: r.prover_time_s, kb: r.proof_size_bytes_core / 1000 }))
  const big = bench.part_b_scaling_sweep.at(-1)
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-5">
      <p className="text-slate-300 mb-4">
        Even for a layer with <b>{big.params.toLocaleString()} weights</b>, the fast check proves in <b>{big.prover_time_s.toFixed(2)} s</b>,
        and the core proof stays around <b>{(big.proof_size_bytes_core / 1000).toFixed(1)} KB</b>. The deep check can’t be measured at
        these sizes: each new size needs a new circuit and a new trusted setup.
      </p>
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 20, right: 10, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" vertical={false} />
            <XAxis dataKey="label" stroke="#64748b" fontSize={12} />
            <YAxis stroke="#64748b" fontSize={12} unit=" s" />
            <Tooltip
              contentStyle={{ background: '#0d1220', border: '1px solid #334155', borderRadius: 8 }}
              formatter={(v) => [`${v.toFixed(3)} s`, 'Prover time']}
            />
            <Bar dataKey="t" fill="#38bdf8" radius={[4, 4, 0, 0]}>
              <LabelList dataKey="t" position="top" fill="#cbd5e1" fontSize={11} formatter={(v) => `${v.toFixed(3)}s`} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="text-[11px] text-slate-500 mt-2">Measured · results/sumcheck_benchmark.json (part B scaling sweep)</div>
    </div>
  )
}

export default function ReceiptCheck() {
  const { data, error } = usePaperSummary()
  const bench = data?.sumcheck_benchmark
  const a = bench?.part_a_same_statement
  const speedup = a ? Math.round(a.groth16.prover_time_s / a.tensor_sumcheck.prover_time_s) : null

  return (
    <div className="space-y-12">
      <PageHeader step="Step 2 of 5 · Tier 1" title="Proving the homework was real" tech="Tensor-SumCheck (fast path) + Groth16 zk-SNARK (deep escalation)">
        Before anyone looks at what an update says, we check that it could actually have come from training. The fast check runs on
        every update. The slow, airtight check is kept for escalation.
      </PageHeader>

      <Analogy>
        A receipt check at a shop exit. The fast check looks at the receipt’s format, totals and stamp in a second. The deep check
        re-scans every item in the bag. It’s airtight, but you can’t do it for every customer.
      </Analogy>

      {a && (
        <div className="grid md:grid-cols-3 gap-4">
          <div className="rounded-xl border border-sky-500/30 bg-sky-500/[0.05] p-5">
            <div className="text-xs text-slate-400">Fast check · same tiny statement</div>
            <div className="text-3xl font-semibold mono text-sky-200 mt-1">{secs(a.tensor_sumcheck.prover_time_s)}</div>
          </div>
          <div className="rounded-xl border border-violet-500/30 bg-violet-500/[0.05] p-5">
            <div className="text-xs text-slate-400">Deep check · same tiny statement</div>
            <div className="text-3xl font-semibold mono text-violet-200 mt-1">{secs(a.groth16.prover_time_s)}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#111726] p-5">
            <div className="text-xs text-slate-400">Fast check is roughly</div>
            <div className="text-3xl font-semibold text-slate-100 mt-1">{speedup?.toLocaleString()}× faster</div>
            <div className="text-[11px] text-slate-500 mt-1">to prove, in the recorded benchmark. It is not zero-knowledge; Groth16 is.</div>
          </div>
        </div>
      )}
      <ErrorBox error={error} />

      <Section title="Try it: pick a partner, run both checks">
        <LiveComparison />
      </Section>

      <Section title="The loophole we closed" tech="Rank tautology → rank bounded by declared sample count">
        <BreakFix
          broken={
            <>
              A naive fast check lets the partner say how “complex” its update is. Every possible set of numbers can be described at
              some complexity, so a cheater just claims whatever complexity fits, and <b>pure noise passes</b>.
            </>
          }
          fixed={
            <>
              The allowed complexity is locked to the number of training samples the partner declared up front. The server then
              recomputes the update’s real complexity itself. A real step over 4 samples can’t exceed complexity 4, so invented
              numbers get caught.
              <div className="text-sm text-amber-300/90 mt-3">
                Honest limit: this only bites when the declared samples are fewer than the layer’s width. In our live multi-sample
                training rounds the declared count (samples × epochs) is larger than the 64–128-wide layers, so the bound doesn’t bind
                there. It does bind in the reference circuit and in the wide-layer sweep.
              </div>
            </>
          }
        />
      </Section>

      {bench && (
        <Section title="Does it scale?" tech="Prover time vs layer size">
          <ScalingChart bench={bench} />
        </Section>
      )}

      <NextStep to="/peer-filter" label="Step 3: The peer filter">
        The poisoner passed both checks. Here is how we catch it.
      </NextStep>
    </div>
  )
}
