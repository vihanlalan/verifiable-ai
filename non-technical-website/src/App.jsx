import { useEffect, useRef, useState } from 'react'
import { ROGUE_MODES, simulateHospitalRound } from './lib/hospitalSim'

const DEFAULT_CONFIG = {
  hospitalCount: 5,
  rogueMode: 'sleeper',
  loudness: 50,
  specialtyDiff: 3,
  depositAmount: 10,
  round: 5,
  sleeperWakeRound: 5,
}

function ShieldIcon({ className = 'w-6 h-6' }) {
  return (
    <svg viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
      <rect width="32" height="32" rx="7" fill="#244C3B" />
      <path d="M16 7v18M7 16h18" stroke="#F7F4EC" strokeWidth="3.2" strokeLinecap="round" />
      <circle cx="24" cy="8" r="3" fill="#B69A59" />
    </svg>
  )
}

function CheckIcon({ className = 'w-4 h-4' }) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M4.5 10.5l3.5 3.5 7.5-8" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function CrossIcon({ className = 'w-4 h-4' }) {
  return (
    <svg viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M5.5 5.5l9 9m0-9l-9 9" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" />
    </svg>
  )
}

export default function App() {
  const [config, setConfig] = useState(DEFAULT_CONFIG)
  const [playing, setPlaying] = useState(false)
  const [showOldAverage, setShowOldAverage] = useState(false)
  const timerRef = useRef(null)

  useEffect(() => () => clearInterval(timerRef.current), [])

  const update = (patch) => setConfig((prev) => ({ ...prev, ...patch }))

  function playRounds() {
    clearInterval(timerRef.current)
    setPlaying(true)
    setConfig((prev) => ({ ...prev, round: 1 }))
    let current = 1
    timerRef.current = setInterval(() => {
      current += 1
      setConfig((prev) => ({ ...prev, round: current }))
      if (current >= 5) {
        clearInterval(timerRef.current)
        setPlaying(false)
      }
    }, 1000)
  }

  function resetDefaults() {
    clearInterval(timerRef.current)
    setPlaying(false)
    setConfig(DEFAULT_CONFIG)
  }

  const sim = simulateHospitalRound(config)
  const maxPull = Math.max(...sim.hospitals.map((h) => h.updateMagnitude), 5)

  return (
    <div className="min-h-screen bg-[#F7F4EC] text-[#292F2A]">
      {/* Simple Top Bar */}
      <header className="sticky top-0 z-20 border-b border-[#D9D0BA] bg-[#F7F4EC]/95 backdrop-blur-sm">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-15 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <ShieldIcon className="w-7 h-7" />
            <div>
              <div className="text-sm font-bold text-[#292F2A] leading-none">Hospital AI Safety Guide</div>
              <div className="text-[11px] text-[#5A625B] mt-0.5">Simple Interactive Overview</div>
            </div>
          </div>
          <nav className="hidden sm:flex items-center gap-5 text-xs font-semibold text-[#244C3B]">
            <a href="#problem" className="hover:underline">The Problem</a>
            <a href="#dashboard" className="hover:underline">Interactive Dashboard</a>
            <a href="#solution" className="hover:underline">Our 4-Layer Solution</a>
          </nav>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 sm:px-6 py-10 space-y-14">
        {/* 1. PROBLEM STATEMENT AT THE TOP */}
        <section id="problem" className="space-y-6 pb-8 border-b border-[#D9D0BA]">
          <div className="space-y-3 max-w-3xl">
            <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.08em] text-[#244C3B]">
              <span className="inline-block w-5 h-px bg-[#B69A59]" />
              The Hospital Problem Statement
            </div>
            <h1 className="text-3xl sm:text-4xl font-bold text-[#292F2A] leading-[1.15]">
              Hospitals want to build one shared medical AI—without sharing private patient records.
            </h1>
            <p className="text-base text-[#5A625B] leading-relaxed">
              Privacy laws forbid hospitals from sending patient files to a central database. Instead, each hospital studies its own records
              and sends back only learning notes to improve one shared AI. Because nobody can see inside another hospital’s walls, three
              serious problems happen:
            </p>
          </div>

          <div className="grid md:grid-cols-3 gap-4">
            <div className="border border-[#C2B69A] bg-[#EFE8D6]/55 rounded-md p-5 space-y-1.5">
              <div className="text-xs font-bold uppercase tracking-wider text-[#BD684B]">Problem 1 · Fake Effort</div>
              <h2 className="text-base font-bold text-[#292F2A]">A partner can submit invented numbers</h2>
              <p className="text-sm text-[#5A625B] leading-relaxed">
                Since the coordinator cannot view raw patient charts, a dishonest partner can skip training and send made-up numbers.
              </p>
            </div>
            <div className="border border-[#C2B69A] bg-[#EFE8D6]/55 rounded-md p-5 space-y-1.5">
              <div className="text-xs font-bold uppercase tracking-wider text-[#BD684B]">Problem 2 · Loud Sabotage</div>
              <h2 className="text-base font-bold text-[#292F2A]">One rogue hospital can hijack the AI</h2>
              <p className="text-sm text-[#5A625B] leading-relaxed">
                A compromised hospital can intentionally teach wrong medical labels (e.g., reading a “3” as a “7”) and shout 50× louder to
                overpower everyone else.
              </p>
            </div>
            <div className="border border-[#C2B69A] bg-[#EFE8D6]/55 rounded-md p-5 space-y-1.5">
              <div className="text-xs font-bold uppercase tracking-wider text-[#6D5623]">Problem 3 · Unfair Bans</div>
              <h2 className="text-base font-bold text-[#292F2A]">Honest specialty clinics get wrongly dropped</h2>
              <p className="text-sm text-[#5A625B] leading-relaxed">
                A children’s or specialty clinic naturally sees different patients. Simple outlier detectors mistake that difference for an
                attack and kick out honest hospitals.
              </p>
            </div>
          </div>
        </section>

        {/* 2. INTERACTIVE HOSPITAL DASHBOARD */}
        <section id="dashboard" className="space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
            <div className="space-y-1">
              <div className="text-xs font-semibold uppercase tracking-[0.08em] text-[#244C3B]">Interactive Hospital Simulator</div>
              <h2 className="text-2xl sm:text-3xl font-bold text-[#292F2A]">Change any hospital number and watch our solution respond</h2>
              <p className="text-sm text-[#5A625B]">
                Adjust the number of hospitals, how the rogue partner behaves, how loud it shouts, or how unique the specialty clinic is.
              </p>
            </div>
            <button
              type="button"
              onClick={resetDefaults}
              className="px-3.5 py-2 rounded-md text-xs font-semibold border border-[#C2B69A] bg-[#EFE8D6] hover:bg-[#E9DFC9] text-[#292F2A] shrink-0 cursor-pointer"
            >
              Reset to Default Scenario
            </button>
          </div>

          {/* Controls Grid */}
          <div className="border border-[#C2B69A] bg-[#EFE8D6]/60 rounded-md p-5 sm:p-6 space-y-6">
            {/* Attack / Behavior selector */}
            <div className="space-y-2">
              <div className="text-xs font-semibold uppercase tracking-wider text-[#5A625B]">
                1. Choose what the last hospital (Partner {config.hospitalCount}) is doing
              </div>
              <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
                {ROGUE_MODES.map((m) => {
                  const active = config.rogueMode === m.id
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => update({ rogueMode: m.id })}
                      className={`text-left rounded-md border p-3 transition-colors cursor-pointer ${
                        active
                          ? 'bg-[#244C3B] text-[#F7F4EC] border-[#244C3B]'
                          : 'bg-[#F7F4EC] text-[#292F2A] border-[#C2B69A] hover:bg-[#E9DFC9]/60'
                      }`}
                    >
                      <div className="text-sm font-bold">{m.label}</div>
                      <div className={`text-xs mt-0.5 leading-snug ${active ? 'text-[#E9DFC9]' : 'text-[#5A625B]'}`}>{m.summary}</div>
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Sliders */}
            <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-5 pt-2 border-t border-[#D9D0BA]">
              <label className="space-y-1.5 block">
                <div className="flex justify-between text-xs font-semibold text-[#292F2A]">
                  <span>Total hospitals</span>
                  <span className="text-[#244C3B]">{config.hospitalCount} hospitals</span>
                </div>
                <input
                  type="range"
                  min={4}
                  max={10}
                  value={config.hospitalCount}
                  onChange={(e) => update({ hospitalCount: Number(e.target.value) })}
                  className="w-full"
                />
                <div className="text-[11px] text-[#5A625B]">Range: 4 to 10 hospitals</div>
              </label>

              <label className="space-y-1.5 block">
                <div className="flex justify-between text-xs font-semibold text-[#292F2A]">
                  <span>Rogue loudness</span>
                  <span className="text-[#BD684B]">{config.loudness}× louder</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={100}
                  disabled={config.rogueMode === 'none'}
                  value={config.loudness}
                  onChange={(e) => update({ loudness: Number(e.target.value) })}
                  className="w-full disabled:opacity-40"
                />
                <div className="text-[11px] text-[#5A625B]">
                  {config.rogueMode === 'none' ? 'Select a rogue behavior to adjust' : 'How hard it tries to overpower others'}
                </div>
              </label>

              <label className="space-y-1.5 block">
                <div className="flex justify-between text-xs font-semibold text-[#292F2A]">
                  <span>Specialty clinic uniqueness</span>
                  <span className="text-[#244C3B]">Level {config.specialtyDiff} / 5</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  value={config.specialtyDiff}
                  onChange={(e) => update({ specialtyDiff: Number(e.target.value) })}
                  className="w-full"
                />
                <div className="text-[11px] text-[#5A625B]">How different Hospital 1’s patients are</div>
              </label>

              <label className="space-y-1.5 block">
                <div className="flex justify-between text-xs font-semibold text-[#292F2A]">
                  <span>Security deposit each</span>
                  <span className="text-[#244C3B]">${config.depositAmount}k</span>
                </div>
                <input
                  type="range"
                  min={5}
                  max={50}
                  step={5}
                  value={config.depositAmount}
                  onChange={(e) => update({ depositAmount: Number(e.target.value) })}
                  className="w-full"
                />
                <div className="text-[11px] text-[#5A625B]">Forfeited if caught cheating</div>
              </label>
            </div>

            {/* Round Controls */}
            <div className="flex flex-wrap items-center justify-between gap-4 pt-3 border-t border-[#D9D0BA]">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-[#5A625B] mr-1">Training Round:</span>
                {[1, 2, 3, 4, 5].map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => update({ round: r })}
                    className={`w-9 h-9 rounded text-sm font-bold border transition-colors cursor-pointer ${
                      config.round === r
                        ? 'bg-[#292F2A] text-[#F7F4EC] border-[#292F2A]'
                        : 'bg-[#F7F4EC] text-[#292F2A] border-[#C2B69A] hover:bg-[#E9DFC9]'
                    }`}
                  >
                    {r}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={playRounds}
                  disabled={playing}
                  className="ml-2 px-3.5 py-2 rounded text-xs font-semibold bg-[#BD684B] hover:bg-[#9E5238] text-[#F7F4EC] disabled:opacity-50 cursor-pointer"
                >
                  {playing ? 'Playing Rounds…' : 'Play Rounds 1 → 5'}
                </button>
              </div>

              {config.rogueMode === 'sleeper' && (
                <label className="flex items-center gap-2 text-xs font-medium text-[#292F2A]">
                  <span>Sleeper activates at round:</span>
                  <select
                    value={config.sleeperWakeRound}
                    onChange={(e) => update({ sleeperWakeRound: Number(e.target.value) })}
                    className="bg-[#F7F4EC] border border-[#C2B69A] rounded px-2 py-1 text-xs font-semibold"
                  >
                    {[2, 3, 4, 5].map((r) => (
                      <option key={r} value={r}>Round {r}</option>
                    ))}
                  </select>
                </label>
              )}
            </div>
          </div>

          {/* Outcome Comparison: Without Protection vs With Our 4-Layer Solution */}
          <div className="grid md:grid-cols-2 gap-4">
            <div
              className={`border rounded-md p-5 space-y-3 ${
                sim.rogueActiveNow ? 'border-[#A8382B]/45 bg-[#FBEAE7]/65' : 'border-[#C2B69A] bg-[#F7F4EC]'
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="text-xs font-bold uppercase tracking-wider text-[#A8382B]">Without Protection (Ordinary Averaging)</div>
                <span className="text-xs font-semibold text-[#5A625B]">Round {config.round}</span>
              </div>
              <div className="grid grid-cols-2 gap-4 pt-1">
                <div>
                  <div className="text-xs text-[#5A625B]">Shared AI Accuracy</div>
                  <div className={`text-3xl font-bold mt-0.5 ${sim.rogueActiveNow ? 'text-[#A8382B]' : 'text-[#292F2A]'}`}>
                    {sim.unprotectedAccuracy.toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[#5A625B]">Wrong-Diagnosis Rate</div>
                  <div className={`text-3xl font-bold mt-0.5 ${sim.rogueActiveNow ? 'text-[#A8382B]' : 'text-[#292F2A]'}`}>
                    {sim.unprotectedMistakeRate.toFixed(1)}%
                  </div>
                </div>
              </div>
              <p className="text-sm text-[#292F2A]">
                {sim.rogueActiveNow
                  ? `Corrupted: ${sim.hospitals[sim.rogueIndex].name} mixes directly into the shared model${
                      config.rogueMode === 'fake_math' ? ' with fabricated numbers.' : ` at ${config.loudness}× volume.`
                    }`
                  : 'All hospitals are honest this round, so ordinary averaging works.'}
              </p>
            </div>

            <div className="border-2 border-[#244C3B] bg-[#E6F2EC]/55 rounded-md p-5 space-y-3">
              <div className="flex items-center justify-between">
                <div className="text-xs font-bold uppercase tracking-wider text-[#244C3B]">With Our Constant 4-Layer Solution</div>
                <span className="text-xs font-semibold text-[#1E6B4B]">Protected</span>
              </div>
              <div className="grid grid-cols-2 gap-4 pt-1">
                <div>
                  <div className="text-xs text-[#5A625B]">Shared AI Accuracy</div>
                  <div className="text-3xl font-bold text-[#244C3B] mt-0.5">{sim.protectedAccuracy.toFixed(1)}%</div>
                </div>
                <div>
                  <div className="text-xs text-[#5A625B]">Wrong-Diagnosis Rate</div>
                  <div className="text-3xl font-bold text-[#244C3B] mt-0.5">{sim.protectedMistakeRate.toFixed(1)}%</div>
                </div>
              </div>
              <p className="text-sm text-[#292F2A]">
                {sim.rogueActiveNow
                  ? `${sim.hospitals[sim.rogueIndex].name} was caught and blocked before changing the shared AI, and its $${config.depositAmount}k deposit was forfeited.`
                  : 'Every honest hospital’s work is verified, merged safely, and permanently logged.'}
              </p>
            </div>
          </div>

          {/* Hospital-by-Hospital Table */}
          <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md overflow-hidden">
            <div className="bg-[#EFE8D6] border-b border-[#D9D0BA] px-5 py-3.5 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-bold text-[#292F2A]">What happened to each hospital in Round {config.round}</h3>
                <div className="text-xs text-[#5A625B]">Every hospital goes through the exact same checks</div>
              </div>
              <label className="flex items-center gap-2 text-xs font-medium text-[#292F2A] cursor-pointer">
                <input
                  type="checkbox"
                  checked={showOldAverage}
                  onChange={(e) => setShowOldAverage(e.target.checked)}
                />
                Compare with old average-based filter
              </label>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead>
                  <tr className="border-b border-[#D9D0BA] text-xs uppercase tracking-wider text-[#5A625B] bg-[#F7F4EC]">
                    <th className="px-4 py-2.5 font-semibold">Hospital</th>
                    <th className="px-4 py-2.5 font-semibold">Update Size</th>
                    <th className="px-4 py-2.5 font-semibold">Layer 1: Receipt</th>
                    <th className="px-4 py-2.5 font-semibold">Layer 2: Peer Score</th>
                    {showOldAverage && <th className="px-4 py-2.5 font-semibold">Old Average Score</th>}
                    <th className="px-4 py-2.5 font-semibold">Final Decision</th>
                    <th className="px-4 py-2.5 font-semibold text-right">Deposit</th>
                  </tr>
                </thead>
                <tbody>
                  {sim.hospitals.map((h) => {
                    const barWidth = Math.max(6, (h.updateMagnitude / maxPull) * 100)
                    return (
                      <tr
                        key={h.id}
                        className={`border-b border-[#D9D0BA] last:border-b-0 ${
                          h.isAttackingThisRound ? 'bg-[#FBEAE7]/45' : h.isSpecialty ? 'bg-[#EFE8D6]/35' : ''
                        }`}
                      >
                        <td className="px-4 py-3">
                          <div className="font-semibold text-[#292F2A]">{h.name}</div>
                          <div className="text-xs text-[#5A625B]">{h.roleLabel}</div>
                        </td>
                        <td className="px-4 py-3 w-44">
                          <div className="flex items-center gap-2">
                            <div className="flex-1 h-2.5 rounded bg-[#E9DFC9]">
                              <div
                                className={`h-2.5 rounded ${h.isAttackingThisRound ? 'bg-[#A8382B]' : 'bg-[#244C3B]'}`}
                                style={{ width: `${barWidth}%` }}
                              />
                            </div>
                            <span className="text-xs font-semibold w-10 text-right">{h.updateMagnitude.toFixed(1)}×</span>
                          </div>
                        </td>
                        <td className="px-4 py-3 text-xs font-semibold">
                          {h.layer1Status === 'blocked' ? (
                            <span className="text-[#A8382B]">Rejected (fake math)</span>
                          ) : (
                            <span className="text-[#1E6B4B]">Passed</span>
                          )}
                        </td>
                        <td className="px-4 py-3 text-xs">
                          {h.layer1Status === 'blocked' ? (
                            <span className="text-[#5A625B]">—</span>
                          ) : (
                            <span className={`font-semibold ${h.blockedByLayer2 ? 'text-[#A8382B]' : 'text-[#292F2A]'}`}>
                              {h.peerScore.toFixed(2)} <span className="text-[#5A625B] font-normal">/ {sim.cutoff} limit</span>
                            </span>
                          )}
                        </td>
                        {showOldAverage && (
                          <td className="px-4 py-3 text-xs">
                            {h.layer1Status === 'blocked' ? (
                              '—'
                            ) : (
                              <span className={h.blockedByOldFilter ? 'text-[#8A5612] font-semibold' : 'text-[#5A625B]'}>
                                {h.oldAverageScore.toFixed(2)} {h.blockedByOldFilter ? '(would drop!)' : '(missed)'}
                              </span>
                            )}
                          </td>
                        )}
                        <td className="px-4 py-3">
                          {h.accepted ? (
                            <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#1E6B4B] bg-[#E6F2EC] px-2.5 py-1 rounded">
                              <CheckIcon className="w-3.5 h-3.5" /> Kept
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#A8382B] bg-[#FBEAE7] px-2.5 py-1 rounded">
                              <CrossIcon className="w-3.5 h-3.5" /> Blocked
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-3 text-right text-xs font-semibold">
                          {h.depositForfeited ? (
                            <span className="text-[#A8382B]">$0 (Forfeited)</span>
                          ) : (
                            <span className="text-[#1E6B4B]">${h.depositAfter}k Safe</span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* 3. OUR CONSTANT 4-LAYER SOLUTION ARCHITECTURE (NON-TECHNICAL EXPLANATIONS) */}
        <section id="solution" className="bg-[#E9DFC9] border border-[#C2B69A] rounded-md p-6 sm:p-8 space-y-6">
          <div className="max-w-3xl space-y-1.5">
            <div className="text-xs font-semibold uppercase tracking-[0.08em] text-[#244C3B]">
              Our Constant Solution Architecture
            </div>
            <h2 className="text-2xl sm:text-3xl font-bold text-[#292F2A]">
              Four layers that never change—no matter how the hospital numbers change
            </h2>
            <p className="text-sm text-[#5A625B] leading-relaxed">
              Every hospital update passes through these same four layers in order. Below is a plain-English explanation of what each layer
              does, why it is essential, and how it reacted to your settings above.
            </p>
          </div>

          <div className="grid md:grid-cols-2 gap-5">
            {sim.layers.map((layer) => {
              const badgeStyles = {
                ok: 'bg-[#E6F2EC] text-[#1E6B4B] border-[#1E6B4B]/25',
                caught: 'bg-[#244C3B] text-[#F7F4EC] border-[#244C3B]',
                caution: 'bg-[#FBF3E2] text-[#8A5612] border-[#B69A59]/50',
              }
              return (
                <div key={layer.number} className="bg-[#F7F4EC] border border-[#C2B69A] rounded-md p-5 flex flex-col justify-between gap-4">
                  <div className="space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold uppercase tracking-wider text-[#244C3B]">{layer.number}</span>
                      <span className={`text-[11px] font-semibold px-2.5 py-0.5 rounded border ${badgeStyles[layer.tone]}`}>
                        {layer.tone === 'caught' ? 'Threat Stopped' : layer.tone === 'caution' ? 'Attention' : 'Passing Cleanly'}
                      </span>
                    </div>
                    <h3 className="text-lg font-bold text-[#292F2A]">{layer.name}</h3>
                    <div className="space-y-2 text-sm">
                      <p className="text-[#292F2A] leading-relaxed">
                        <strong className="text-[#244C3B]">What it does:</strong> {layer.whatItDoes}
                      </p>
                      <p className="text-[#5A625B] leading-relaxed">
                        <strong className="text-[#292F2A]">Why it matters:</strong> {layer.whyItMatters}
                      </p>
                    </div>
                  </div>

                  <div className="pt-3 border-t border-[#D9D0BA] text-xs text-[#292F2A] bg-[#EFE8D6]/55 -mx-5 -mb-5 px-5 py-3 rounded-b-md">
                    <span className="font-semibold uppercase tracking-wider text-[#6D5623] block mb-0.5">Live response to your settings</span>
                    {layer.liveStatus}
                  </div>
                </div>
              )
            })}
          </div>
        </section>
      </main>

      <footer className="border-t border-[#D9D0BA] bg-[#292F2A] text-[#E9DFC9] mt-10">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-xs">
          <div>
            <strong className="text-[#F7F4EC]">Hospital AI Safety Guide</strong> · Interactive non-technical overview of our 4-layer hospital protection system.
          </div>
          <div className="text-[#C2B69A]">
            Interactive simulation for easy exploration · Existing technical console remains untouched on port 5173.
          </div>
        </div>
      </footer>
    </div>
  )
}
