import { useEffect, useRef, useState } from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'
import { api } from '../api'
import { CheckIcon, CrossIcon, PlayIcon } from '../components/Icons'
import { Analogy, Callout, ErrorBox, NextStep, PageHeader, Section } from '../components/story'
import { Button, DisclosurePanel, Spinner, Tag } from '../components/ui'
import { ATTACK_LABELS, DEFENSE_LABELS, findRow, pct, usePaperSummary } from '../lib/data'

const HONEST = [1.0, 1.15, 0.9, 1.08, 0.95]
const K = 3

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
  const zScore = std === 0 ? 0 : (att - mean) / std

  const med = median(values)
  const mad = 1.4826 * median(values.map((v) => Math.abs(v - med)))
  const madScore = mad === 0 ? 0 : (att - med) / mad

  const r5 = telemetry?.at(-1)

  const panel = (isRobust, title, score, rule) => {
    const caught = score > K
    return (
      <div
        className={`border rounded-md p-5 space-y-3 ${
          isRobust ? 'border-[#244C3B]/45 bg-[#E6F2EC]/45' : 'border-[#A8382B]/40 bg-[#FBEAE7]/45'
        }`}
      >
        <div>
          <div className="font-bold text-[#292F2A]">{title}</div>
          <div className="text-xs mono text-[#5A625B]">{rule}</div>
        </div>
        <div>
          <div className="text-xs text-[#5A625B]">Attacker suspicion score</div>
          <div className="text-3xl font-bold mono text-[#292F2A]">{score.toFixed(2)}</div>
        </div>
        <div className="relative h-3 rounded bg-[#E9DFC9]">
          <div
            className={`h-3 rounded ${caught ? 'bg-[#244C3B]' : 'bg-[#A8382B]'}`}
            style={{ width: `${Math.min(100, (score / Math.max(K * 2, score)) * 100)}%` }}
          />
          <div
            className="absolute -top-1 -bottom-1 w-0.5 bg-[#292F2A]"
            style={{ left: `${(K / Math.max(K * 2, score)) * 100}%` }}
          />
        </div>
        <div className="flex items-center justify-between text-xs">
          <span className="text-[#5A625B]">Alarm threshold = {K}</span>
          {caught ? (
            <span className="inline-flex items-center gap-1 font-semibold text-[#1E6B4B]">
              <CheckIcon className="w-3.5 h-3.5" /> Caught
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 font-semibold text-[#A8382B]">
              <CrossIcon className="w-3.5 h-3.5" /> Evaded detection
            </span>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-4">
      <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="loud-slider" className="text-sm font-medium text-[#292F2A]">
            Attacker scaling multiplier: <strong className="mono text-[#BD684B]">{loud}×</strong>
          </label>
          <Tag tone="neutral">Interactive illustration (6 clients)</Tag>
        </div>
        <input
          id="loud-slider"
          type="range"
          min={1}
          max={100}
          value={loud}
          onChange={(e) => setLoud(Number(e.target.value))}
          className="w-full"
        />
        <div className="flex items-end gap-2 h-24 pt-2">
          {values.map((v, i) => (
            <div key={i} className="flex-1 flex flex-col items-center gap-1">
              <div
                className={`w-full rounded-t ${i === values.length - 1 ? 'bg-[#A8382B]' : 'bg-[#244C3B]'}`}
                style={{ height: `${Math.max(4, (Math.log10(v + 1) / Math.log10(101)) * 78)}px` }}
              />
              <div className="text-[10px] text-[#5A625B]">{i === values.length - 1 ? 'Attacker' : `Honest ${i + 1}`}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid md:grid-cols-2 gap-4">
        {panel(false, 'Mean & Standard Deviation (fails)', zScore, '(x − mean) / sample std-dev')}
        {panel(true, 'Median & MAD (FedVerify)', madScore, '(x − median) / (1.4826 · MAD)')}
      </div>

      <Callout tone="info" title="Why mean/std-dev breaks at any amplification">
        Because the attacker’s update is included in both the mean and standard deviation, shouting louder stretches the ruler itself. With 6
        clients, a z-score can never exceed <span className="mono">{((6 - 1) / Math.sqrt(6)).toFixed(2)}</span> (5/√6)—always below an alarm
        level of {K}. Median and MAD ignore extreme single outliers, so louder attacks stand out more sharply.
        {r5 && (
          <span className="block mt-2 text-xs text-[#5A625B]">
            In our recorded 5-hospital Round 5, the attacker scored <strong className="text-[#292F2A]">{r5.tier2_scores_by_client['4'].toFixed(2)}</strong>{' '}
            against a cut-off of <strong className="text-[#292F2A]">{r5.tier2_threshold.toFixed(2)}</strong>.
          </span>
        )}
      </Callout>
    </div>
  )
}

function FalseAlarms({ baseline }) {
  const rows = ['standard_svd', 'cos_defense', 'dw_svd', 'fltrust']
    .map((d) => ({ d, fpr: findRow(baseline, d, 'targeted_label_flip')?.fpr_mean }))
    .filter((r) => r.fpr !== undefined && r.fpr !== null)
  const max = Math.max(...rows.map((r) => r.fpr), 0.01)

  return (
    <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md p-5 space-y-4">
      <div className="text-sm font-medium text-[#292F2A]">Share of honest heterogeneous partners falsely dropped (lower is better)</div>
      <div className="space-y-3">
        {rows.map(({ d, fpr }) => (
          <div key={d} className="flex items-center gap-3">
            <div className={`w-36 text-sm ${d === 'dw_svd' ? 'text-[#244C3B] font-bold' : 'text-[#292F2A]'}`}>
              {DEFENSE_LABELS[d]}
            </div>
            <div className="flex-1 h-6 rounded bg-[#E9DFC9]">
              <div
                className={`h-6 rounded ${d === 'dw_svd' ? 'bg-[#244C3B]' : d === 'standard_svd' ? 'bg-[#BD684B]' : 'bg-[#5A625B]'}`}
                style={{ width: `${Math.max(1.5, (fpr / max) * 100)}%` }}
              />
            </div>
            <div className="w-16 text-right mono text-sm font-semibold text-[#292F2A]">{pct(fpr)}</div>
          </div>
        ))}
      </div>
      <p className="text-xs text-[#5A625B] leading-relaxed">
        FLTrust achieves 0% exclusion because it re-weights rather than hard-dropping, but requires a clean server-side root dataset. Krum,
        Trimmed Mean, and Bulyan blend/select coordinates without binary exclusions.
      </p>
      <div className="text-[11px] text-[#5A625B]">
        Measured · results/baseline_comparison_results.json · all-honest control runs, 8 clients, 5 seeds
      </div>
    </div>
  )
}

const LAB_ATTACKS = [
  { id: 'label_flip', label: 'Label flip' },
  { id: 'label_flip_scaled', label: '50× loud boost' },
  { id: 'targeted_backdoor', label: 'Sneaky backdoor' },
  { id: 'adaptive_norm', label: 'Size-disguised' },
  { id: 'none', label: 'No attack' },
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
          type="button"
          onClick={() => onChange(o.id)}
          className={`px-3 py-1.5 rounded text-sm font-medium border transition-colors cursor-pointer ${
            value === o.id
              ? 'border-[#244C3B] bg-[#244C3B] text-[#F7F4EC]'
              : 'border-[#C2B69A] bg-[#F7F4EC] text-[#292F2A] hover:bg-[#E9DFC9]'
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
    <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-6 space-y-5">
      <div className="space-y-2">
        <div className="text-xs font-semibold uppercase tracking-wider text-[#5A625B]">1. Select an attack (Partner {MAL} attacks)</div>
        <Pills options={LAB_ATTACKS} value={attack} onChange={setAttack} />
      </div>
      <div className="space-y-2">
        <div className="text-xs font-semibold uppercase tracking-wider text-[#5A625B]">2. Select a defense</div>
        <Pills options={LAB_DEFENSES} value={defense} onChange={setDefense} />
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <Button onClick={run} disabled={status === 'running'}>
          {status === 'running' ? <Spinner /> : <PlayIcon className="w-4 h-4" />}
          {status === 'running' ? 'Training 6 rounds on MNIST…' : 'Run live FL simulation'}
        </Button>
        <span className="text-xs text-[#5A625B]">7 partners · 6 rounds · live PyTorch MNIST training (~30–90 s)</span>
      </div>

      {rows.length > 0 && (
        <div className="grid lg:grid-cols-2 gap-5 bg-[#F7F4EC] border border-[#D9D0BA] rounded-md p-4">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chart} margin={{ top: 10, right: 12, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#D9D0BA" />
                <XAxis dataKey="round" stroke="#5A625B" fontSize={12} />
                <YAxis stroke="#5A625B" fontSize={12} domain={[0, 100]} unit="%" />
                <Tooltip contentStyle={{ background: '#292F2A', border: '1px solid #C2B69A', borderRadius: 6, color: '#F7F4EC' }} />
                <Legend />
                <Line type="monotone" dataKey="accuracy" name="Model Accuracy %" stroke="#244C3B" strokeWidth={2.5} dot />
                {hasAttack && <Line type="monotone" dataKey="asr" name="3s misclassified as 7s %" stroke="#A8382B" strokeWidth={2.5} dot />}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-[#5A625B] mb-2">Round {last.round} per-partner decisions</div>
            {last.clients ? (
              <div className="space-y-1.5">
                {last.clients.map((c) => (
                  <div
                    key={c.client_id}
                    className="flex items-center justify-between text-xs rounded px-3 py-2 bg-[#EFE8D6]/60 border border-[#D9D0BA]"
                  >
                    <span className="font-medium text-[#292F2A]">
                      Partner {c.client_id}
                      {hasAttack && c.client_id === MAL ? ' (attacker)' : ' (honest)'}
                    </span>
                    <span className="flex items-center gap-3">
                      {c.score !== null && <span className="mono text-[#5A625B]">{c.score.toFixed(2)}</span>}
                      {c.excluded ? (
                        <span className={`font-semibold ${hasAttack && c.client_id === MAL ? 'text-[#1E6B4B]' : 'text-[#8A5612]'}`}>
                          dropped
                        </span>
                      ) : (
                        <span className={`font-semibold ${hasAttack && c.client_id === MAL ? 'text-[#A8382B]' : 'text-[#5A625B]'}`}>
                          kept
                        </span>
                      )}
                    </span>
                  </div>
                ))}
                {last.threshold != null && <div className="text-[11px] text-[#5A625B] pt-1 mono">Cut-off threshold: {last.threshold.toFixed(2)}</div>}
              </div>
            ) : (
              <p className="text-sm text-[#5A625B]">This defense blends or trims coordinates rather than issuing per-partner exclusions.</p>
            )}
          </div>
        </div>
      )}

      {status === 'done' && last && (
        <Callout tone="info" title="Live run summary">
          Final accuracy <strong className="mono">{pct(last.accuracy)}</strong>
          {hasAttack && (
            <>
              {' '}· attack success rate <strong className="mono">{pct(last.asr)}</strong> (percentage of test-set 3s misclassified as 7).
            </>
          )}{' '}
          Single short runs vary; see the 5-seed scorecard below for steady averages.
        </Callout>
      )}
      <ErrorBox error={error} />
    </div>
  )
}

function Scorecard({ baseline }) {
  const defenses = ['standard_svd', 'dw_svd', 'krum', 'trimmed_mean', 'bulyan', 'cos_defense', 'fltrust']
  const attacks = ['targeted_label_flip', 'gradient_boosting', 'targeted_backdoor', 'adaptive_norm_backdoor']
  const best = {}
  for (const a of attacks) {
    best[a] = Math.min(...defenses.map((d) => findRow(baseline, d, a)?.asr_mean ?? Infinity))
  }

  const cell = (v, isBest) => {
    const tone = v > 0.3 ? 'text-[#A8382B] font-semibold' : v > 0.1 ? 'text-[#8A5612]' : 'text-[#292F2A]'
    return (
      <span className={`${tone} ${isBest ? 'underline decoration-[#244C3B] decoration-2 underline-offset-4 font-bold' : ''}`}>
        {pct(v)}
      </span>
    )
  }

  return (
    <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs uppercase tracking-wider text-[#292F2A] bg-[#E9DFC9] border-b border-[#C2B69A]">
            <th className="px-4 py-3 font-semibold">Defense</th>
            <th className="px-4 py-3 font-semibold">Honest excluded ↓</th>
            {attacks.map((a) => (
              <th key={a} className="px-4 py-3 font-semibold">
                ASR: {ATTACK_LABELS[a]} ↓
              </th>
            ))}
            <th className="px-4 py-3 font-semibold">Needs clean server data</th>
          </tr>
        </thead>
        <tbody>
          {defenses.map((d) => (
            <tr key={d} className={`border-b border-[#D9D0BA] ${d === 'dw_svd' ? 'bg-[#E6F2EC]/55' : ''}`}>
              <td className={`px-4 py-2.5 ${d === 'dw_svd' ? 'text-[#244C3B] font-bold' : 'text-[#292F2A] font-medium'}`}>
                {DEFENSE_LABELS[d]}
              </td>
              <td className="px-4 py-2.5 mono">{pct(findRow(baseline, d, attacks[0])?.fpr_mean)}</td>
              {attacks.map((a) => {
                const r = findRow(baseline, d, a)
                return (
                  <td key={a} className="px-4 py-2.5 mono" title={r ? `± ${pct(r.asr_std)} across ${r.n_seeds} seeds` : ''}>
                    {r ? cell(r.asr_mean, r.asr_mean === best[a]) : '—'}
                  </td>
                )
              })}
              <td className="px-4 py-2.5 text-[#5A625B]">{d === 'fltrust' ? 'Yes' : 'No'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="px-4 py-3 text-xs text-[#5A625B] bg-[#EFE8D6]/50">
        Measured · 7 defenses × (4 attacks + control) × 5 seeds = 175 runs · underlined values mark the lowest attack success per column · hover
        a cell for seed standard deviation.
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
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 space-y-12">
      <PageHeader
        eyebrow="Demo Lab 03 · Tier 2 Peer Filter"
        title="Catching saboteurs without punishing diverse honest partners"
        tech="Distribution-Whitened SVD (DW-SVD) · Median/MAD threshold · 7-defense comparison"
      >
        Tier 1 confirms the math was real. Tier 2 compares updates against one another to spot poisoned directions while preserving legitimate
        non-IID diversity.
      </PageHeader>

      <Analogy title="Comparing homework across different schools">
        If one student’s answers point the opposite way from everyone else, that is suspicious. Yet a student transferring from another school
        may use a valid, unfamiliar method. A robust filter must distinguish unusual honesty from sabotage.
      </Analogy>

      <Section title="1. Why the average fails: self-masking simulation" tech="Mean/std-dev vs Median/MAD">
        <SelfMasking telemetry={data?.pipeline_telemetry} />
      </Section>

      <Section title="2. Protecting unusual honest partners" tech="Measured false-positive rates across 175 runs">
        {baseline ? <FalseAlarms baseline={baseline} /> : <ErrorBox error={error} />}
      </Section>

      <Section title="3. Live attack-vs-defense playground" tech="POST /api/fl/run · Real multi-round MNIST training">
        <DefenseLab />
      </Section>

      <Section title="4. Honest 175-run scorecard across all 7 defenses">
        {baseline && <Scorecard baseline={baseline} />}
        {dwBackdoor && (
          <Callout tone="warning" title="Transparent trade-off: subtle final-layer backdoors">
            DW-SVD achieves the lowest false-exclusion rate among filtering defenses (7.5%) and blocks 50× scaling (1.6% ASR). However, against
            a subtle final-layer backdoor, attack success averaged <strong>{pct(dwBackdoor.asr_mean)}</strong> (± {pct(dwBackdoor.asr_std)}),
            where Bulyan (<strong>{pct(bulyanBackdoor?.asr_mean)}</strong>) and Trimmed Mean (<strong>{pct(tmBackdoor?.asr_mean)}</strong>) are
            far stronger.
          </Callout>
        )}
      </Section>

      <DisclosurePanel title="Technical breakdown: how DW-SVD computes scores">
        <p>
          In <span className="mono text-xs">fedverify/security/spectral_filter.py</span>, updates are whitened to discount expected non-IID
          variance, projected onto top singular vectors, scored via Median/MAD, and logged with a deterministic{' '}
          <span className="mono text-xs">tier2_certificate_sha256</span>.
        </p>
      </DisclosurePanel>

      <NextStep to="/blockchain-judge" label="Lab 04: Tier 3 Blockchain Judge">
        Record model lineage, enforce stakes, and audit individual weights on an EVM.
      </NextStep>
    </div>
  )
}
