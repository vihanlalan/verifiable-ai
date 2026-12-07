import { useState } from 'react'
import { api } from '../api'
import { Button, Spinner } from '../components/ui'
import { PageHeader, Section, Analogy, Callout, BreakFix, NextStep, ErrorBox } from '../components/story'

const FUNCTIONS = [
  { fn: 'submitUpdate', plain: 'Accepts a partner’s update', gate: 'inline require()' },
  { fn: 'commitModel', plain: 'Saves a new shared model version', gate: 'onlyAggregator modifier' },
  { fn: 'slashClient', plain: 'Confiscates a deposit', gate: 'onlyAggregator modifier' },
]

function GateDiagram() {
  return (
    <svg viewBox="0 0 720 170" className="w-full max-w-3xl" role="img" aria-label="Every path from entrance to vault passes the security gate">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
        </marker>
      </defs>
      <g fontFamily="Inter, system-ui, sans-serif" fontSize="14">
        <rect x="10" y="40" width="140" height="56" rx="10" fill="#1e293b" stroke="#475569" />
        <text x="80" y="66" textAnchor="middle" fill="#e2e8f0">Entrance</text>
        <text x="80" y="84" textAnchor="middle" fill="#64748b" fontSize="11">function call</text>

        <rect x="250" y="40" width="190" height="56" rx="10" fill="#312e81" stroke="#818cf8" />
        <text x="345" y="66" textAnchor="middle" fill="#e0e7ff">🛡️ Security gate</text>
        <text x="345" y="84" textAnchor="middle" fill="#a5b4fc" fontSize="11">require() → JUMPI</text>

        <rect x="540" y="40" width="170" height="56" rx="10" fill="#064e3b" stroke="#34d399" />
        <text x="625" y="66" textAnchor="middle" fill="#d1fae5">💾 Save to vault</text>
        <text x="625" y="84" textAnchor="middle" fill="#6ee7b7" fontSize="11">SSTORE</text>

        <rect x="275" y="125" width="140" height="38" rx="10" fill="#4c0519" stroke="#fb7185" />
        <text x="345" y="149" textAnchor="middle" fill="#fecdd3">🚫 Blocked (revert)</text>

        <line x1="150" y1="68" x2="246" y2="68" stroke="#94a3b8" strokeWidth="2" markerEnd="url(#arr)" />
        <line x1="440" y1="68" x2="536" y2="68" stroke="#94a3b8" strokeWidth="2" markerEnd="url(#arr)" />
        <text x="488" y="60" textAnchor="middle" fill="#64748b" fontSize="11">passed</text>
        <line x1="345" y1="96" x2="345" y2="121" stroke="#94a3b8" strokeWidth="2" markerEnd="url(#arr)" />
        <text x="382" y="114" fill="#64748b" fontSize="11">failed</text>
      </g>
    </svg>
  )
}

function ResultGrid({ cells }) {
  const lookup = (fn, opt) => cells.find((c) => c.function === fn && c.optimizer === opt)
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-slate-400 border-b border-slate-800">
            <th className="px-4 py-3 font-medium">Critical function</th>
            <th className="px-4 py-3 font-medium">Compiler optimizer</th>
            <th className="px-4 py-3 font-medium">Real contract (lock present)</th>
            <th className="px-4 py-3 font-medium">Sabotaged copy (lock deleted)</th>
          </tr>
        </thead>
        <tbody>
          {FUNCTIONS.flatMap((f) =>
            ['OFF', 'ON'].map((opt, i) => {
              const c = lookup(f.fn, opt)
              return (
                <tr key={f.fn + opt} className="border-b border-slate-800/60">
                  {i === 0 && (
                    <td rowSpan={2} className="px-4 py-2.5 align-top">
                      <div className="text-slate-200">{f.plain}</div>
                      <div className="text-[11px] mono text-slate-500">{f.fn} · {f.gate}</div>
                    </td>
                  )}
                  <td className="px-4 py-2.5 text-slate-400">{opt}</td>
                  <td className="px-4 py-2.5">
                    {!c ? '—' : c.honest_pass ? <span className="text-emerald-300">✓ Every path guarded</span> : <span className="text-rose-300">✕ Unguarded path found</span>}
                  </td>
                  <td className="px-4 py-2.5">
                    {!c ? '—' : c.mutant_caught ? <span className="text-amber-300">🚨 Caught the missing lock</span> : <span className="text-rose-300">✕ Missed it</span>}
                  </td>
                </tr>
              )
            }),
          )}
        </tbody>
      </table>
    </div>
  )
}

export default function SafetyAudit() {
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [showLog, setShowLog] = useState(false)

  async function run() {
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      setResult(await api.runMutationTests())
    } catch (e) {
      setError(e)
    } finally {
      setBusy(false)
    }
  }

  const caught = result?.cells?.filter((c) => c.mutant_caught).length ?? 0
  const total = result?.cells?.length ?? 0

  return (
    <div className="space-y-12">
      <PageHeader step="Step 5 of 5 · Compiler safety" title="Are the locks still there after compiling?" tech="Optimizer-differential guard-dominance checking (dominator trees over EVM bytecode) + mutation testing">
        The blockchain judge is only as trustworthy as its code. We don’t just read the human-written source. We inspect the machine
        code that actually runs.
      </PageHeader>

      <Analogy title="Like airport security">
        Saving anything to the contract’s vault is like boarding a plane, and the security check is the metal detector. The inspector
        reads the final building plans (the compiled bytecode, not the architect’s sketch) and proves that <b>every</b> corridor from
        the entrance to the plane goes through the detector.
      </Analogy>

      <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 flex justify-center">
        <GateDiagram />
      </div>

      <BreakFix
        broken={
          <>
            Auditors usually read the Solidity source. But the compiler, especially with optimization on, rewrites that code. If a check
            ever got dropped or moved after the “save”, the source would still look perfectly safe.
          </>
        }
        fixed={
          <>
            The inspector disassembles the compiled bytecode, builds a map of every possible path through each function, and checks
            mathematically that the security gate <i>dominates</i> the save: no path reaches the vault without passing the gate. It
            repeats this with the optimizer <b>off and on</b>.
          </>
        }
      />

      <Section title="Run the inspector live, including a sabotage test" tech="scripts/mutation_test_judge.py">
        <div className="flex flex-wrap items-center gap-3">
          <Button onClick={run} disabled={busy}>
            {busy ? <Spinner /> : '▶ Inspect all 3 critical functions (optimizer off and on)'}
          </Button>
          {busy && <span className="text-sm text-slate-500">Compiling with solc, disassembling, building path maps… (a minute or two)</span>}
        </div>
        <ErrorBox error={error} />
        {result && (
          <>
            <ResultGrid cells={result.cells || []} />
            <Callout tone={result.passed ? 'success' : 'danger'} title={result.passed ? `All checks passed · sabotage caught ${caught}/${total} times` : 'Some checks failed'}>
              Why sabotage our own contract? To prove the inspector isn’t a rubber stamp. We silently delete each lock and confirm it
              notices every time.
            </Callout>
            <button onClick={() => setShowLog((v) => !v)} className="text-xs text-slate-500 hover:text-slate-300">
              {showLog ? '▾ Hide' : '▸ Show'} raw inspector log
            </button>
            {showLog && (
              <pre className="text-xs mono text-slate-400 whitespace-pre-wrap bg-slate-950/60 rounded-lg p-4 max-h-[400px] overflow-auto">{result.output}</pre>
            )}
          </>
        )}
        <Callout tone="warning" title="Honest limit">
          The sabotage test deletes <code>require()</code> gates by hand. It doesn’t replay historical Solidity compiler bugs, so it
          shows the inspector catches a missing gate, not that it would catch every possible compiler fault.
        </Callout>
      </Section>

      <NextStep to="/benchmarks" label="All measured data">
        Every number on these pages, the full scorecards, and what’s still open.
      </NextStep>
    </div>
  )
}
