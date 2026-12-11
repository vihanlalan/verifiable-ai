import { useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LabelList } from 'recharts'
import { api } from '../api'
import { PlayIcon } from '../components/Icons'
import { Analogy, BreakFix, Callout, ErrorBox, NextStep, PageHeader, Section, Verdict } from '../components/story'
import { Button, DisclosurePanel, Spinner, Tag } from '../components/ui'
import { secs, usePaperSummary } from '../lib/data'

const SCENARIOS = [
  {
    id: 'honest',
    title: 'Honest partner',
    badge: 'Legitimate SGD step',
    body: 'Trained normally on its declared batch of 4 samples.',
  },
  {
    id: 'forged',
    title: 'Fake-math cheater',
    badge: 'Fabricated weights',
    body: 'Skipped training and submitted invented random numbers instead.',
  },
  {
    id: 'poisoned',
    title: 'Sneaky label poisoner',
    badge: 'Corrupted labels, valid math',
    body: 'Changed its training labels on purpose, then executed the training math honestly.',
  },
]

function CheckPanel({ kind, result, running, skippedDeep }) {
  const fast = kind === 'fast'
  return (
    <div
      className={`border rounded-md p-5 space-y-4 ${
        fast ? 'border-[#244C3B]/45 bg-[#F7F4EC]' : 'border-[#292F2A] bg-[#292F2A] text-[#F7F4EC]'
      }`}
    >
      <div className="space-y-1">
        <div className="flex items-center justify-between gap-2">
          <div className={`text-base font-bold ${fast ? 'text-[#244C3B]' : 'text-[#E9DFC9]'}`}>
            {fast ? 'Fast Check · Tensor-SumCheck' : 'Deep Escalation · Groth16 zk-SNARK'}
          </div>
          <Tag tone={fast ? 'forest' : 'brass'}>{fast ? 'Every update' : 'Escalation'}</Tag>
        </div>
        <p className={`text-xs leading-relaxed ${fast ? 'text-[#5A625B]' : 'text-[#C2B69A]'}`}>
          {fast
            ? 'Verifies update rank ≤ declared batch size on a realistic 64×32 dense layer.'
            : 'Re-checks all 91,074 R1CS arithmetic constraints of an 8→4→2 quantized SGD step.'}
        </p>
      </div>

      <dl className="grid grid-cols-2 gap-y-2 text-sm border-t border-b py-3 border-current/15">
        <dt className={fast ? 'text-[#5A625B]' : 'text-[#C2B69A]'}>Live proving time</dt>
        <dd className="mono text-right font-semibold">{running ? <Spinner /> : secs(result?.prover_time_s)}</dd>
        <dt className={fast ? 'text-[#5A625B]' : 'text-[#C2B69A]'}>Trusted setup needed</dt>
        <dd className="text-right">{fast ? 'No' : 'Yes'}</dd>
        <dt className={fast ? 'text-[#5A625B]' : 'text-[#C2B69A]'}>Zero-knowledge</dt>
        <dd className="text-right">{fast ? 'No' : 'Yes'}</dd>
        {fast && result && (
          <>
            <dt className="text-[#5A625B]">Declared samples (max rank)</dt>
            <dd className="mono text-right font-semibold text-[#292F2A]">{result.claimed_batch_size}</dd>
            <dt className="text-[#5A625B]">Observed update rank</dt>
            <dd
              className={`mono text-right font-semibold ${
                result.observed_rank > result.claimed_batch_size ? 'text-[#A8382B]' : 'text-[#1E6B4B]'
              }`}
            >
              {result.observed_rank}
            </dd>
          </>
        )}
      </dl>

      <div className="space-y-2">
        <div>
          {running ? (
            <span className={`text-sm ${fast ? 'text-[#5A625B]' : 'text-[#C2B69A]'}`}>Running proof check…</span>
          ) : skippedDeep && !fast ? (
            <span className="text-xs text-[#C2B69A]">Skipped (run fast check only, or enable Groth16 when circuits are compiled)</span>
          ) : (
            <Verdict ok={result?.accepted} okText="PASSED" badText="REJECTED" />
          )}
        </div>
        {result && !running && (
          <p className={`text-sm leading-relaxed ${fast ? 'text-[#292F2A]' : 'text-[#E9DFC9]'}`}>{result.reason}</p>
        )}
      </div>
    </div>
  )
}

function LiveComparison() {
  const [scenario, setScenario] = useState('forged')
  const [runDeep, setRunDeep] = useState(false)
  const [result, setResult] = useState(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)

  async function run(overrideDeep) {
    const deepFlag = typeof overrideDeep === 'boolean' ? overrideDeep : runDeep
    if (typeof overrideDeep === 'boolean') setRunDeep(overrideDeep)
    setRunning(true)
    setError(null)
    setResult(null)
    try {
      setResult(await api.snarkCompare({ scenario, run_groth16: deepFlag }))
    } catch (e) {
      setError(e)
    } finally {
      setRunning(false)
    }
  }

  const ran = result?.scenario
  const is503 = String(error || '').includes('503') && String(error || '').includes('Groth16 circuit artifacts')

  return (
    <div className="space-y-5">
      <div className="grid md:grid-cols-3 gap-3">
        {SCENARIOS.map((s) => {
          const active = scenario === s.id
          return (
            <button
              key={s.id}
              type="button"
              onClick={() => {
                setScenario(s.id)
                setResult(null)
                setError(null)
              }}
              className={`text-left rounded-md border p-4 transition-colors cursor-pointer ${
                active
                  ? 'border-[#244C3B] bg-[#EFE8D6] ring-1 ring-[#244C3B]'
                  : 'border-[#C2B69A] bg-[#F7F4EC] hover:bg-[#EFE8D6]/60'
              }`}
            >
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#244C3B]">{s.badge}</div>
              <div className="font-bold text-[#292F2A] mt-1">{s.title}</div>
              <div className="text-sm text-[#5A625B] mt-1 leading-relaxed">{s.body}</div>
            </button>
          )
        })}
      </div>

      <div className="flex flex-wrap items-center gap-4 bg-[#EFE8D6]/60 border border-[#D9D0BA] rounded-md px-4 py-3">
        <Button onClick={() => run()} disabled={running}>
          {running ? <Spinner /> : <PlayIcon className="w-4 h-4" />}
          {runDeep ? 'Run fast + deep checks live' : 'Run fast check live (Tensor-SumCheck)'}
        </Button>
        <label className="flex items-center gap-2 text-sm text-[#292F2A] cursor-pointer">
          <input type="checkbox" checked={runDeep} onChange={(e) => setRunDeep(e.target.checked)} />
          Include Groth16 zk-SNARK deep check (requires compiled circuits; takes 5–25 s)
        </label>
      </div>

      <div className="grid md:grid-cols-2 gap-4">
        <CheckPanel kind="fast" result={result?.fast} running={running} />
        <CheckPanel kind="deep" result={result?.deep} running={running && runDeep} skippedDeep={!runDeep && !result?.deep} />
      </div>

      <ErrorBox error={error} />
      {is503 && (
        <div className="flex items-center gap-3">
          <Button variant="secondary" onClick={() => run(false)}>
            Run Tensor-SumCheck fast check now
          </Button>
        </div>
      )}

      {ran === 'poisoned' && result?.fast?.accepted && (
        <Callout tone="warning" title="Why both checks accept the label poisoner—and why that is expected">
          The arithmetic really was executed faithfully; the partner lied about its local labels. A cryptographic receipt proves{' '}
          <em>honest computation</em>, not <em>honest training data</em>. Detecting poisoned labels is why updates proceed to{' '}
          <strong>Tier 2 (the Peer Filter)</strong>.
        </Callout>
      )}

      {ran === 'forged' && result?.fast && !result.fast.accepted && (
        <Callout tone="success" title="Invented numbers fail the rank check immediately">
          A genuine gradient update over {result.fast.claimed_batch_size} samples has matrix rank at most {result.fast.claimed_batch_size}.
          The fabricated update exhibited rank {result.fast.observed_rank}, so Tensor-SumCheck rejected it in{' '}
          <span className="mono">{secs(result.fast.prover_time_s)}</span>.
        </Callout>
      )}

      {ran === 'honest' && result?.fast?.accepted && (
        <Callout tone="success" title="Honest update accepted in milliseconds">
          Observed rank ({result.fast.observed_rank}) is within the declared batch size ({result.fast.claimed_batch_size}), and all Fiat–Shamir
          sum-check rounds and polynomial openings verified against the submitted weights.
        </Callout>
      )}
    </div>
  )
}

function ScalingChart({ bench }) {
  const rows = bench.part_b_scaling_sweep.map((r) => ({
    label: r.label.replace('~', ''),
    t: r.prover_time_s,
    kb: r.proof_size_bytes_core / 1000,
  }))
  const big = bench.part_b_scaling_sweep.at(-1)
  return (
    <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md p-5 space-y-4">
      <p className="text-sm text-[#292F2A] leading-relaxed">
        Even on a dense layer with <strong>{big.params.toLocaleString()} weights</strong>, Tensor-SumCheck proves in{' '}
        <strong className="mono">{big.prover_time_s.toFixed(2)} s</strong> while keeping the core proof around{' '}
        <strong className="mono">{(big.proof_size_bytes_core / 1000).toFixed(1)} KB</strong>. Groth16 cannot practically compile at this scale
        without regenerating new circuits and trusted setups per layer shape.
      </p>
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 20, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#D9D0BA" vertical={false} />
            <XAxis dataKey="label" stroke="#5A625B" fontSize={12} />
            <YAxis stroke="#5A625B" fontSize={12} unit=" s" />
            <Tooltip
              contentStyle={{ background: '#292F2A', border: '1px solid #C2B69A', borderRadius: 6, color: '#F7F4EC' }}
              formatter={(v) => [`${v.toFixed(3)} s`, 'Prover time']}
            />
            <Bar dataKey="t" fill="#244C3B" radius={[3, 3, 0, 0]}>
              <LabelList dataKey="t" position="top" fill="#292F2A" fontSize={11} formatter={(v) => `${v.toFixed(3)}s`} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="text-xs text-[#5A625B]">Measured · results/sumcheck_benchmark.json (part B scaling sweep)</div>
    </div>
  )
}

export default function ReceiptCheck() {
  const { data, error } = usePaperSummary()
  const bench = data?.sumcheck_benchmark
  const a = bench?.part_a_same_statement
  const speedup = a ? Math.round(a.groth16.prover_time_s / a.tensor_sumcheck.prover_time_s) : null

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 space-y-12">
      <PageHeader
        eyebrow="Demo Lab 02 · Tier 1 Receipt Check"
        title="Proving real training math happened—in milliseconds"
        tech="Tensor-SumCheck (fast path) + Groth16 zk-SNARK (91,074 constraints)"
      >
        Before comparing updates across partners, Tier 1 asks whether an update could physically have come from a genuine training step.
      </PageHeader>

      <Analogy title="Like a receipt check at a store exit">
        The fast check inspects the receipt’s format, totals, and structure in milliseconds. The deep check re-scans every item in the bag
        under zero-knowledge cryptography—airtight, but far too expensive to run on every routine update.
      </Analogy>

      {a && (
        <div className="grid md:grid-cols-3 gap-4">
          <div className="border border-[#244C3B]/40 bg-[#EFE8D6]/50 rounded-md p-5">
            <div className="text-xs text-[#5A625B]">Tensor-SumCheck (same 8→4→2 step)</div>
            <div className="text-3xl font-bold mono text-[#244C3B] mt-1">{secs(a.tensor_sumcheck.prover_time_s)}</div>
          </div>
          <div className="border border-[#C2B69A] bg-[#292F2A] text-[#F7F4EC] rounded-md p-5">
            <div className="text-xs text-[#C2B69A]">Groth16 zk-SNARK (same 8→4→2 step)</div>
            <div className="text-3xl font-bold mono text-[#E9DFC9] mt-1">{secs(a.groth16.prover_time_s)}</div>
          </div>
          <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md p-5">
            <div className="text-xs text-[#5A625B]">Proving speedup</div>
            <div className="text-3xl font-bold text-[#BD684B] mt-1">{speedup?.toLocaleString()}× faster</div>
            <div className="text-xs text-[#5A625B] mt-1">Measured benchmark; SumCheck is not zero-knowledge.</div>
          </div>
        </div>
      )}
      <ErrorBox error={error} />

      <Section title="Try it live: pick a partner scenario" subtitle="Drives POST /api/snark/compare against real backend provers.">
        <LiveComparison />
      </Section>

      <Section title="Closing the rank-tautology loophole" tech="Rank bound locked to declared sample count">
        <BreakFix
          broken={
            <>
              If a fast check lets the participant choose its own rank bound after computing an update, any arbitrary noise matrix fits some
              rank—meaning fabricated numbers pass undetected.
            </>
          }
          fixed={
            <>
              FedVerify locks the allowed rank to the batch size declared before training. A real SGD step over 4 samples has rank ≤ 4; random
              noise on a 64×32 layer exhibits rank 32 and fails immediately.
              <div className="mt-3 text-sm text-[#784A0E] bg-[#FBF3E2] border border-[#B69A59]/50 rounded p-3">
                <strong>Honest limitation:</strong> In multi-sample live rounds where declared <span className="mono">samples × epochs</span>{' '}
                exceeds the 64–128 hidden layer width, the rank bound does not bind. It binds in the <span className="mono">B = 4</span>{' '}
                reference circuit and the wide-layer scaling sweep.
              </div>
            </>
          }
        />
      </Section>

      {bench && (
        <Section title="Scaling across layer sizes" tech="Measured · results/sumcheck_benchmark.json">
          <ScalingChart bench={bench} />
        </Section>
      )}

      <DisclosurePanel title="Technical breakdown: how Tensor-SumCheck and Groth16 differ">
        <p>
          In <span className="mono text-xs">fedverify/security/tensor_sumcheck.py</span>, the prover commits to the weight transition matrix
          and runs Fiat–Shamir sum-check rounds over the padded tensor without trusted setup. In{' '}
          <span className="mono text-xs">fedverify/security/circuits/gradient_step.circom</span>, Groth16 proves exact fixed-point SGD over
          Poseidon-committed weights and batch data (91,074 constraints).
        </p>
      </DisclosurePanel>

      <NextStep to="/peer-filter" label="Lab 03: Tier 2 Peer Filter">
        The label poisoner passed Tier 1 because its math was honest. See how DW-SVD catches it next.
      </NextStep>
    </div>
  )
}
