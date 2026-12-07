import { useEffect, useRef, useState } from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import { api } from '../api'
import { Button, Spinner } from '../components/ui'
import { PageHeader, Section, Analogy, Callout, NextStep, ErrorBox } from '../components/story'
import { usePaperSummary, DEFENSE_LABELS, ATTACK_LABELS, findRow, pct } from '../lib/data'

// ---------------------------------------------------------------------------
// A. Self-masking, computed live from the slider (illustration, not a run)
// ---------------------------------------------------------------------------

const HONEST = [1.0, 1.15, 0.9, 1.08, 0.95]
const K = 3 // classic “3-sigma” alarm rule, applied to both yardsticks

function median(xs) {
  const s = [...xs].sort((a, b) => a - b)
  const m = Math.floor(s.length / 2)
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

function SelfMasking({ telemetry }) {
  const [loud, setLoud] = useState(50)
  const values = [...HONEST, 1.0 * loud]
  const att = values.at(-1)

  const mean = values.reduce((a, b) => a + b, 0) / values.length
  const std = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / (values.length - 1))
  const zScore = (att - mean) / std

  const med = median(values)
  const mad = 1.4826 * median(values.map((v) => Math.abs(v - med)))
  const madScore = (att - med) / mad

  const r5 = telemetry?.at(-1)

  const panel = (good, title, score, rule) => (
    <div className={`rounded-xl border p-5 ${good ? 'border-emerald-500/40 bg-emerald-500/[0.04]' : 'border-rose-500/40 bg-rose-500/[0.04]'}`}>
      <div className={`font-semibold ${good ? 'text-emerald-200' : 'text-rose-200'}`}>{title}</div>
      <div className="text-[11px] mono text-slate-500 mb-3">{rule}</div>
      <div className="text-sm text-slate-400">Attacker’s suspicion score</div>
      <div className="text-3xl mono font-semibold text-slate-100">{score.toFixed(2)}</div>
      <div className="relative h-3 rounded bg-slate-800 mt-3">
        <div
          className={`h-3 rounded ${score > K ? 'bg-rose-500' : 'bg-slate-500'}`}
          style={{ width: `${Math.min(100, (score / Math.max(K * 2, score)) * 100)}%` }}
        />
        <div className="absolute -top-1 -bottom-1 w-0.5 bg-white/80" style={{ left: `${(K / Math.max(K * 2, score)) * 100}%` }} />
      </div>
      <div className="text-[11px] text-slate-500 mt-1">White line = alarm level ({K})</div>
      <div className="mt-3 font-semibold">
        {score > K ? <span className="text-emerald-300">✓ Caught</span> : <span className="text-rose-300">✕ Evaded detection</span>}
      </div>
    </div>
  )

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-[#111726] p-5">
        <label className="block text-sm text-slate-300 mb-2">
          How much louder does the attacker shout? <b className="mono text-slate-100">{loud}×</b>
        </label>
        <input type="range" min={1} max={100} value={loud} onChange={(e) => setLoud(Number(e.target.value))} className="w-full" />
        <div className="flex items-end gap-2 h-24 mt-4">
          {values.map((v, i) => (
            <div key={i} className="flex-1 flex flex-col items-center gap-1">
              <div
                className={`w-full rounded-t ${i === values.length - 1 ? 'bg-rose-500' : 'bg-emerald-500/70'}`}
                style={{ height: `${Math.max(3, (Math.log10(v + 1) / Math.log10(101)) * 88)}px` }}
              />
              <div className="text-[10px] text-slate-500">{i === values.length - 1 ? 'attacker' : `honest ${i + 1}`}</div>
            </div>
          ))}
        </div>
      </div>
      <div className="grid md:grid-cols-2 gap-4">
        {panel(false, '❌ Old way: average & spread', zScore, '(x − mean) / sample std-dev')}
        {panel(true, '✅ Our yardstick: median & MAD', madScore, '(x − median) / (1.4826 · MAD)')}
      </div>
      <Callout tone="info" title="Why the old way fails no matter how loud the attacker is">
        The attacker’s own value is part of the average and the spread. The louder it shouts, the more it stretches the ruler that
        measures it. With 6 participants the score can never get above {((6 - 1) / Math.sqrt(6)).toFixed(2)} (that’s 5/√6), however loud the
        attacker is. That’s below the alarm level of {K}. The median doesn’t move when one value goes wild, so the louder the attacker, the clearer it stands out.
        {r5 && (
          <span className="block mt-2 text-slate-400">
            In the recorded 5-hospital run, the attacker scored <b className="text-slate-200">{r5.tier2_scores_by_client['4'].toFixed(2)}</b>{' '}
            against a cut-off of <b className="text-slate-200">{r5.tier2_threshold.toFixed(2)}</b> and was dropped.
          </span>
        )}
      </Callout>
      <div className="text-[11px] text-slate-500">
        Illustration with 5 honest values. The real filter applies the same median/MAD rule to each update’s projection onto the main
        direction of disagreement (SVD), after whitening.
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// B. False alarms on honest-but-different partners (measured)
// ---------------------------------------------------------------------------

function FalseAlarms({ baseline }) {
  const rows = ['standard_svd', 'cos_defense', 'dw_svd', 'fltrust']
    .map((d) => ({ d, fpr: findRow(baseline, d, 'targeted_label_flip')?.fpr_mean }))
    .filter((r) => r.fpr !== undefined && r.fpr !== null)
  const max = Math.max(...rows.map((r) => r.fpr), 0.01)
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 space-y-3">
      <div className="text-sm text-slate-400">Share of honest partners wrongly kicked out (lower is better)</div>
      {rows.map(({ d, fpr }) => (
        <div key={d} className="flex items-center gap-3">
          <div className={`w-36 text-sm ${d === 'dw_svd' ? 'text-indigo-200 font-semibold' : 'text-slate-300'}`}>{DEFENSE_LABELS[d]}</div>
          <div className="flex-1 h-6 rounded bg-slate-800/60">
            <div
              className={`h-6 rounded ${d === 'dw_svd' ? 'bg-indigo-500' : d === 'standard_svd' ? 'bg-rose-500/80' : 'bg-slate-500'}`}
              style={{ width: `${Math.max(1, (fpr / max) * 100)}%` }}
            />
          </div>
          <div className="w-16 text-right mono text-slate-100">{pct(fpr)}</div>
        </div>
      ))}
      <div className="text-xs text-slate-400 pt-1">
        FLTrust gets 0% here because it never hard-excludes anyone, but it needs a clean dataset held by the server, which the
        others don’t. Krum, Trimmed Mean and Bulyan don’t make yes/no exclusions, so they have no false-alarm rate to compare.
      </div>
      <div className="text-[11px] text-slate-500">
        Measured · results/baseline_comparison_results.json · all-honest control runs, 8 partners, 5 seeds
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// C. Live defense lab
// ---------------------------------------------------------------------------

const LAB_ATTACKS = [
  { id: 'label_flip', label: 'Label flip', hint: 'swaps pairs of labels' },
  { id: 'label_flip_scaled', label: '50× loud boost', hint: 'label flip, scaled 50×' },
  { id: 'targeted_backdoor', label: 'Sneaky backdoor', hint: '3→7, boosted output layer' },
  { id: 'adaptive_norm', label: 'Size-disguised', hint: 'matches honest update size' },
  { id: 'none', label: 'No attack', hint: 'everyone honest' },
]
const LAB_DEFENSES = [
  { id: 'plain_fedavg', label: 'No defense' },
  { id: 'standard_svd', label: 'Standard SVD' },
  { id: 'spectral', label: 'DW-SVD (ours)' },
  { id: 'bulyan', label: 'Bulyan' },
  { id: 'trimmed_mean', label: 'Trimmed Mean' },
  { id: 'krum', label: 'Krum' },
  { id: 'cos_defense', label: 'CosDefense' },
  { id: 'fltrust', label: 'FLTrust' },
]

function Pills({ options, value, onChange }) {
  return (
    <div className="flex flex-wrap gap-2">
      {options.map((o) => (
        <button
          key={o.id}
          onClick={() => onChange(o.id)}
          title={o.hint}
          className={`px-3 py-1.5 rounded-lg text-sm border transition-colors ${
            value === o.id ? 'border-indigo-500 bg-indigo-500/15 text-indigo-100' : 'border-slate-700 text-slate-400 hover:text-slate-200'
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

function DefenseLab() {
  const [attack, setAttack] = useState('label_flip_scaled')
  const [defense, setDefense] = useState('spectral')
  const [rows, setRows] = useState([])
  const [status, setStatus] = useState('idle')
  const [error, setError] = useState(null)
  const [ran, setRan] = useState(null)
  const poll = useRef(null)
  useEffect(() => () => clearInterval(poll.current), [])

  const MAL = 4
  async function run() {
    clearInterval(poll.current)
    setRows([])
    setError(null)
    setStatus('running')
    setRan({ attack, defense })
    try {
      const { job_id } = await api.flRun({ aggregator: defense, attack, num_clients: 7, global_rounds: 6, malicious_id: MAL })
      poll.current = setInterval(async () => {
        try {
          const j = await api.flJob(job_id)
          setRows(j.rows || [])
          if (j.status !== 'running') {
            clearInterval(poll.current)
            setStatus(j.status)
            if (j.error) setError(j.error)
          }
        } catch (e) {
          clearInterval(poll.current)
          setStatus('error')
          setError(e)
        }
      }, 1500)
    } catch (e) {
      setStatus('error')
      setError(e)
    }
  }

  const chart = rows.map((r) => ({ round: r.round, accuracy: +(r.accuracy * 100).toFixed(1), asr: +(r.asr * 100).toFixed(1) }))
  const last = rows.at(-1)
  const hasAttack = ran && ran.attack !== 'none'

  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 space-y-5">
      <div className="space-y-2">
        <div className="text-sm text-slate-400">1. Pick an attack (partner {MAL} is the attacker)</div>
        <Pills options={LAB_ATTACKS} value={attack} onChange={setAttack} />
      </div>
      <div className="space-y-2">
        <div className="text-sm text-slate-400">2. Pick a defense</div>
        <Pills options={LAB_DEFENSES} value={defense} onChange={setDefense} />
      </div>
      <div className="flex items-center gap-3">
        <Button onClick={run} disabled={status === 'running'}>
          {status === 'running' ? <Spinner /> : '▶ Run live simulation'}
        </Button>
        <span className="text-xs text-slate-500">7 partners · 6 rounds · real training on handwritten digits (MNIST) · about 30–90 s</span>
      </div>

      {rows.length > 0 && (
        <div className="grid lg:grid-cols-2 gap-4">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chart} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="round" stroke="#64748b" fontSize={12} />
                <YAxis stroke="#64748b" fontSize={12} domain={[0, 100]} unit="%" />
                <Tooltip contentStyle={{ background: '#0d1220', border: '1px solid #334155', borderRadius: 8 }} />
                <Legend />
                <Line type="monotone" dataKey="accuracy" name="Accuracy" stroke="#34d399" strokeWidth={2} dot />
                {hasAttack && <Line type="monotone" dataKey="asr" name="3s read as 7s (attack success)" stroke="#f43f5e" strokeWidth={2} dot />}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div>
            <div className="text-sm text-slate-400 mb-2">Round {last.round} scorecard</div>
            {last.clients ? (
              <div className="space-y-1">
                {last.clients.map((c) => (
                  <div key={c.client_id} className="flex items-center justify-between text-sm rounded-md px-3 py-1.5 bg-slate-900/60">
                    <span className="text-slate-300">
                      Partner {c.client_id}
                      {hasAttack && c.client_id === MAL ? ' ☠️ attacker' : ' (honest)'}
                    </span>
                    <span className="flex items-center gap-3">
                      {c.score !== null && <span className="mono text-slate-500 text-xs">{c.score.toFixed(2)}</span>}
                      {c.excluded ? (
                        <span className={hasAttack && c.client_id === MAL ? 'text-emerald-300' : 'text-amber-300'}>dropped</span>
                      ) : (
                        <span className={hasAttack && c.client_id === MAL ? 'text-rose-300' : 'text-slate-400'}>kept</span>
                      )}
                    </span>
                  </div>
                ))}
                {last.threshold != null && <div className="text-[11px] text-slate-500 pt-1">Cut-off: {last.threshold.toFixed(2)}</div>}
              </div>
            ) : (
              <div className="text-sm text-slate-500">This defense blends updates instead of dropping partners, so it has no per-partner verdict.</div>
            )}
          </div>
        </div>
      )}
      {status === 'done' && last && (
        <div className="text-sm text-slate-300">
          Final accuracy <b className="mono">{pct(last.accuracy)}</b>
          {hasAttack && (
            <>
              {' '}· attack success <b className="mono">{pct(last.asr)}</b> (share of test-set 3s the model now calls 7)
            </>
          )}
          . A single short run is noisy. The table below averages 5 seeds.
        </div>
      )}
      <ErrorBox error={error} />
    </div>
  )
}

// ---------------------------------------------------------------------------
// D. The honest scorecard (175-run benchmark)
// ---------------------------------------------------------------------------

function Scorecard({ baseline }) {
  const defenses = ['standard_svd', 'dw_svd', 'krum', 'trimmed_mean', 'bulyan', 'cos_defense', 'fltrust']
  const attacks = ['targeted_label_flip', 'gradient_boosting', 'targeted_backdoor', 'adaptive_norm_backdoor']
  const best = {}
  for (const a of attacks) {
    best[a] = Math.min(...defenses.map((d) => findRow(baseline, d, a)?.asr_mean ?? Infinity))
  }

  const cell = (v, isBest) => {
    const tone = v > 0.3 ? 'text-rose-300' : v > 0.1 ? 'text-amber-300' : 'text-slate-200'
    return <span className={`${tone} ${isBest ? 'font-semibold' : ''}`}>{pct(v)}{isBest ? ' ⭐' : ''}</span>
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-slate-400 border-b border-slate-800">
            <th className="px-4 py-3 font-medium">Defense</th>
            <th className="px-4 py-3 font-medium">Honest partners kicked out ↓</th>
            {attacks.map((a) => (
              <th key={a} className="px-4 py-3 font-medium">
                Attack success: {ATTACK_LABELS[a]} ↓
              </th>
            ))}
            <th className="px-4 py-3 font-medium">Needs clean server data?</th>
          </tr>
        </thead>
        <tbody>
          {defenses.map((d) => (
            <tr key={d} className={`border-b border-slate-800/60 ${d === 'dw_svd' ? 'bg-indigo-500/[0.07]' : ''}`}>
              <td className={`px-4 py-2.5 ${d === 'dw_svd' ? 'text-indigo-200 font-semibold' : 'text-slate-200'}`}>{DEFENSE_LABELS[d]}</td>
              <td className="px-4 py-2.5 mono">{pct(findRow(baseline, d, attacks[0])?.fpr_mean)}</td>
              {attacks.map((a) => {
                const r = findRow(baseline, d, a)
                return (
                  <td key={a} className="px-4 py-2.5 mono" title={r ? `± ${pct(r.asr_std)} across ${r.n_seeds} seeds` : ''}>
                    {r ? cell(r.asr_mean, r.asr_mean === best[a]) : '—'}
                  </td>
                )
              })}
              <td className="px-4 py-2.5 text-slate-400">{d === 'fltrust' ? 'Yes' : 'No'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="px-4 py-3 text-[11px] text-slate-500">
        Measured · 7 defenses × (4 attacks + 1 all-honest control) × 5 seeds = 175 runs · 8 partners, 1 attacker · EMNIST-digits
        split by synthetic writer profiles that approximate FEMNIST · “kicked out” is measured in the honest control runs · hover a
        cell for the spread across seeds
      </div>
    </div>
  )
}

export default function PeerFilter() {
  const { data, error } = usePaperSummary()
  const baseline = data?.baseline_comparison
  const dwBackdoor = findRow(baseline, 'dw_svd', 'targeted_backdoor')
  const bulyanBackdoor = findRow(baseline, 'bulyan', 'targeted_backdoor')
  const tmBackdoor = findRow(baseline, 'trimmed_mean', 'targeted_backdoor')

  return (
    <div className="space-y-12">
      <PageHeader step="Step 3 of 5 · Tier 2" title="Catching saboteurs without punishing diversity" tech="Distribution-Whitened SVD (DW-SVD) · median/MAD threshold · heterogeneity discount">
        Tier 1 proved the math was real. Tier 2 asks a different question: does this update pull the shared model somewhere
        nobody else is pulling it?
      </PageHeader>

      <Analogy>
        A teacher comparing homework. If one student’s answers are wildly different, that’s suspicious. But a student from a
        different school who learned a different method shouldn’t be accused of cheating. The filter needs to tell “different”
        from “sabotage”.
      </Analogy>

      <Section title="The “self-masking” trick, and the fix" tech="Mean/std-dev yardstick vs median/MAD yardstick">
        <SelfMasking telemetry={data?.pipeline_telemetry} />
      </Section>

      <Section title="Sparing honest partners with unusual data" tech="False-positive rate · DW-SVD’s heterogeneity discount">
        {baseline ? <FalseAlarms baseline={baseline} /> : <ErrorBox error={error} />}
      </Section>

      <Section title="Try it live: attack vs defense">
        <DefenseLab />
      </Section>

      <Section title="The honest scorecard: all 7 defenses, 4 attacks">
        {baseline && <Scorecard baseline={baseline} />}
        {dwBackdoor && (
          <Callout tone="warning" title="Where DW-SVD is not the best">
            DW-SVD has the lowest false-alarm rate of the filters that drop partners, and it stops the 50× boost. Against a{' '}
            <b>sneaky backdoor</b> that only nudges the final layer, though, the attack succeeded {pct(dwBackdoor.asr_mean)} of the time
            on average, with very high variation between seeds (± {pct(dwBackdoor.asr_std)}). Bulyan ({pct(bulyanBackdoor?.asr_mean)})
            and Trimmed Mean ({pct(tmBackdoor?.asr_mean)}) do much better there. That’s why the scorecard shows every defense rather
            than only ours.
          </Callout>
        )}
      </Section>

      <NextStep to="/blockchain-judge" label="Step 4: The blockchain judge">
        Recording every decision where nobody, including the coordinator, can rewrite it.
      </NextStep>
    </div>
  )
}
