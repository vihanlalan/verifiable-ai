import { useState } from 'react'
import { PageHeader, Section, Analogy, NextStep, Callout } from '../components/story'
import { Tag } from '../components/ui'
import { AlertIcon, CheckIcon, CrossIcon } from '../components/Icons'

const SCENARIOS = [
  {
    id: 'honest',
    label: 'All 5 Hospitals Honest',
    badge: 'Healthy round',
    tone: 'success',
    updates: [
      { id: 0, hospital: 'Hospital 0 (Pediatric clinic)', note: 'Unusual patient mix, honest training', pull: +12, status: 'kept' },
      { id: 1, hospital: 'Hospital 1 (City general)', note: 'Standard handwritten records', pull: +8, status: 'kept' },
      { id: 2, hospital: 'Hospital 2 (Regional)', note: 'Standard handwritten records', pull: +10, status: 'kept' },
      { id: 3, hospital: 'Hospital 3 (Teaching)', note: 'Standard handwritten records', pull: +9, status: 'kept' },
      { id: 4, hospital: 'Hospital 4 (Outpatient)', note: 'Standard handwritten records', pull: +11, status: 'kept' },
    ],
    naiveOutcome: 'Shared model learns accurately from all five hospitals.',
    fedverifyOutcome: 'Tier 1 confirms real math receipts; Tier 2 keeps diverse updates.',
    lesson: 'Without attacks, the system must preserve diverse data sources—especially unusual clinics like Hospital 0.',
  },
  {
    id: 'boost',
    label: 'Partner 4 Sends 50× Poisoned Update',
    badge: 'Model hijacked without FedVerify',
    tone: 'danger',
    updates: [
      { id: 0, hospital: 'Hospital 0', note: 'Honest update', pull: +12, status: 'kept' },
      { id: 1, hospital: 'Hospital 1', note: 'Honest update', pull: +8, status: 'kept' },
      { id: 2, hospital: 'Hospital 2', note: 'Honest update', pull: +10, status: 'kept' },
      { id: 3, hospital: 'Hospital 3', note: 'Honest update', pull: +9, status: 'kept' },
      { id: 4, hospital: 'Hospital 4 (Attacker)', note: 'Flips "3" → "7" and scales 50×', pull: -450, status: 'dropped' },
    ],
    naiveOutcome:
      'In standard averaging (FedAvg), Hospital 4’s −450 pull swamps the four +10 updates, overwriting the shared model.',
    fedverifyOutcome:
      'Tier 2’s Median/MAD peer filter scores Hospital 4 far above the cut-off (42.15 vs 5.68 in our recorded Round 5) and drops it before averaging.',
    lesson: 'Even a single participant can overpower an entire federation unless the coordinator compares updates robustly.',
  },
  {
    id: 'diverse',
    label: 'Naive Filter vs. Unusual Honest Hospital',
    badge: 'False alarm trap',
    tone: 'warning',
    updates: [
      { id: 0, hospital: 'Hospital 0 (Specialty)', note: 'Honest data, different writing style', pull: +38, status: 'kept' },
      { id: 1, hospital: 'Hospital 1', note: 'Standard mix', pull: +9, status: 'kept' },
      { id: 2, hospital: 'Hospital 2', note: 'Standard mix', pull: +10, status: 'kept' },
      { id: 3, hospital: 'Hospital 3', note: 'Standard mix', pull: +8, status: 'kept' },
      { id: 4, hospital: 'Hospital 4', note: 'Standard mix', pull: +11, status: 'kept' },
    ],
    naiveOutcome:
      'A standard SVD filter mistakes Hospital 0’s natural data difference for an attack—dropping honest heterogeneous partners 35.6% of the time in our benchmark.',
    fedverifyOutcome:
      'DW-SVD applies a heterogeneity discount so distinct-but-honest contributors are kept more reliably (7.5% false exclusions across 175 runs).',
    lesson: 'Security cannot simply ban anyone who looks slightly different; losing legitimate diversity hurts model fairness and accuracy.',
  },
]

const FOUR_GAPS = [
  {
    title: '1. The coordinator is blind to raw data',
    everyday: 'Privacy laws forbid hospitals from uploading raw patient images or financial ledgers.',
    risk: 'Because the server only receives weight numbers, a dishonest client can fabricate numbers out of thin air without training at all.',
    fix: 'Tier 1 Receipt Check (Tensor-SumCheck + Groth16)',
  },
  {
    title: '2. Honest math can still teach false labels',
    everyday: 'A partner can deliberately mislabel "3" as "7" on its own machine and run genuine training math on those lies.',
    risk: 'Cryptographic proofs only verify computation—not whether the local training labels were truthful.',
    fix: 'Tier 2 Peer Filter (DW-SVD with Median/MAD)',
  },
  {
    title: '3. Central logs can be quietly rewritten',
    everyday: 'If one central server stores round approvals, nobody else can verify who was excluded or why.',
    risk: 'There is no tamper-evident history of model versions, and caught attackers pay no penalty.',
    fix: 'Tier 3 Blockchain Judge (FedVerifyJudge + BMLP)',
  },
  {
    title: '4. Compiler optimizations can alter contract code',
    everyday: 'Human auditors read Solidity source code, but the blockchain executes compiled EVM bytecode.',
    risk: 'If an optimizing compiler reordered or dropped a require() check, source-only audits would miss it.',
    fix: 'Bytecode Gate-Dominance & Mutation Inspector',
  },
]

export default function Problem() {
  const [selectedId, setSelectedId] = useState('boost')
  const scenario = SCENARIOS.find((s) => s.id === selectedId) || SCENARIOS[1]

  return (
    <div className="space-y-16 pb-16">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-12 space-y-12">
        <PageHeader
          eyebrow="The Problem & Motivation"
          title="Why collaborating on AI without sharing data creates a trust gap"
          tech="Federated Learning · Non-IID data · Poisoning & Byzantine threats"
        >
          Federated learning lets organizations train one shared AI model while keeping raw records inside their own walls. That protects
          privacy—but it also leaves the coordinator blind to what each partner actually sent.
        </PageHeader>

        <Analogy title="A relatable scenario: five hospitals building one diagnostic tool">
          Imagine five hospitals want to train a single model that reads handwritten medical forms. Privacy regulations prevent them from pooling
          patient forms into one database. Instead, each hospital practices on its own forms and sends back only a summary of what the model
          should adjust. The shared model averages all five summaries. <strong>What happens if one hospital is compromised?</strong>
        </Analogy>

        {/* Interactive Scenario Walkthrough */}
        <Section
          title="See what happens during one training round"
          subtitle="Switch between three everyday situations to see why simple averaging—and simple outlier filters—both fail. (Conceptual walkthrough grounded in our recorded experiments.)"
        >
          <div className="flex flex-wrap gap-2">
            {SCENARIOS.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => setSelectedId(s.id)}
                className={`px-4 py-2 rounded-md text-sm font-medium border transition-colors cursor-pointer ${
                  selectedId === s.id
                    ? 'bg-[#244C3B] text-[#F7F4EC] border-[#244C3B]'
                    : 'bg-[#EFE8D6] text-[#292F2A] border-[#C2B69A] hover:bg-[#E9DFC9]'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>

          <div className="border border-[#C2B69A] rounded-md bg-[#EFE8D6]/50 p-6 space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#D9D0BA] pb-3">
              <div className="text-base font-semibold text-[#292F2A]">{scenario.label}</div>
              <Tag tone={scenario.tone}>{scenario.badge}</Tag>
            </div>

            <div className="space-y-2.5">
              {scenario.updates.map((u) => {
                const isMal = u.status === 'dropped'
                const magnitude = Math.min(100, Math.max(8, (Math.abs(u.pull) / 450) * 100))
                return (
                  <div
                    key={u.id}
                    className={`grid sm:grid-cols-12 gap-3 items-center px-3.5 py-2.5 rounded border ${
                      isMal ? 'bg-[#FBEAE7] border-[#A8382B]/40' : 'bg-[#F7F4EC] border-[#D9D0BA]'
                    }`}
                  >
                    <div className="sm:col-span-4">
                      <div className="text-sm font-semibold text-[#292F2A]">{u.hospital}</div>
                      <div className="text-xs text-[#5A625B]">{u.note}</div>
                    </div>
                    <div className="sm:col-span-6 flex items-center gap-3">
                      <div className="flex-1 h-2.5 bg-[#E9DFC9] rounded overflow-hidden">
                        <div
                          className={`h-full rounded ${isMal ? 'bg-[#A8382B]' : 'bg-[#244C3B]'}`}
                          style={{ width: `${magnitude}%` }}
                        />
                      </div>
                      <span className="mono text-xs font-medium w-16 text-right text-[#292F2A]">
                        {u.pull > 0 ? `+${u.pull}` : u.pull}
                      </span>
                    </div>
                    <div className="sm:col-span-2 text-right">
                      {isMal ? (
                        <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#A8382B]">
                          <CrossIcon className="w-3.5 h-3.5" /> Dropped
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#1E6B4B]">
                          <CheckIcon className="w-3.5 h-3.5" /> Kept
                        </span>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>

            <div className="grid md:grid-cols-2 gap-4">
              <div className="border border-[#A8382B]/30 bg-[#FBEAE7]/70 rounded-md p-4 space-y-1">
                <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#A8382B]">
                  <AlertIcon className="w-3.5 h-3.5" /> Without FedVerify
                </div>
                <p className="text-sm text-[#292F2A] leading-relaxed">{scenario.naiveOutcome}</p>
              </div>
              <div className="border border-[#1E6B4B]/30 bg-[#E6F2EC]/70 rounded-md p-4 space-y-1">
                <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#1E6B4B]">
                  <CheckIcon className="w-3.5 h-3.5" /> With FedVerify 2.0
                </div>
                <p className="text-sm text-[#292F2A] leading-relaxed">{scenario.fedverifyOutcome}</p>
              </div>
            </div>

            <Callout tone="info" title="Key takeaway">
              {scenario.lesson}
            </Callout>
          </div>
        </Section>
      </div>

      {/* Four Gaps Band — Warm Sand */}
      <section className="bg-[#E9DFC9] border-y border-[#D9D0BA]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-14 space-y-8">
          <div className="max-w-2xl space-y-2">
            <div className="text-xs font-semibold uppercase tracking-[0.08em] text-[#244C3B]">Why One Defense Is Never Enough</div>
            <h2 className="text-2xl sm:text-3xl font-bold text-[#292F2A]">Four distinct gaps in standard federated learning</h2>
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            {FOUR_GAPS.map((g) => (
              <div key={g.title} className="bg-[#F7F4EC] border border-[#C2B69A] rounded-md p-6 space-y-3">
                <h3 className="text-lg font-bold text-[#292F2A]">{g.title}</h3>
                <p className="text-sm text-[#5A625B] leading-relaxed">{g.everyday}</p>
                <p className="text-sm text-[#292F2A] leading-relaxed">
                  <strong className="text-[#BD684B]">The risk:</strong> {g.risk}
                </p>
                <div className="pt-2 border-t border-[#D9D0BA] text-xs font-semibold text-[#244C3B]">
                  Addressed by: <span className="mono">{g.fix}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="grid md:grid-cols-2 gap-4">
          <NextStep to="/solutions" label="Explore the 4 Solutions">
            See how each FedVerify tier works in plain English and underneath in code.
          </NextStep>
          <NextStep to="/demos/pipeline" label="Watch the Real 5-Round Hospital Run">
            Replay our recorded FEMNIST run where a sleeper attacker activates in Round 5.
          </NextStep>
        </div>
      </div>
    </div>
  )
}
