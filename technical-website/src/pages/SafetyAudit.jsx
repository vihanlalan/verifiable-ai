import { useState } from 'react'
import { api } from '../api'
import { CheckIcon, CrossIcon, PlayIcon } from '../components/Icons'
import { Analogy, BreakFix, Callout, ErrorBox, NextStep, PageHeader, Section } from '../components/story'
import { Button, DisclosurePanel, Spinner } from '../components/ui'

const FUNCTIONS = [
  { fn: 'submitUpdate', plain: 'Accepts a partner’s update', gate: 'inline require()' },
  { fn: 'commitModel', plain: 'Commits a new shared model version', gate: 'onlyAggregator modifier' },
  { fn: 'slashClient', plain: 'Confiscates a partner’s deposit', gate: 'onlyAggregator modifier' },
]

function GateDiagram() {
  return (
    <svg viewBox="0 0 740 180" className="w-full max-w-3xl" role="img" aria-label="Every path from function entrance to storage write passes the security gate">
      <defs>
        <marker id="fv-audit-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="#292F2A" />
        </marker>
      </defs>
      <g fontFamily="Inter, system-ui, sans-serif" fontSize="13">
        <rect x="12" y="42" width="150" height="58" rx="6" fill="#F7F4EC" stroke="#292F2A" strokeWidth="1.6" />
        <text x="87" y="68" textAnchor="middle" fill="#292F2A" fontWeight="600">Function Entry</text>
        <text x="87" y="86" textAnchor="middle" fill="#5A625B" fontSize="11">External call</text>

        <rect x="255" y="42" width="205" height="58" rx="6" fill="#244C3B" stroke="#244C3B" strokeWidth="1.6" />
        <text x="357" y="68" textAnchor="middle" fill="#F7F4EC" fontWeight="600">Security Gate</text>
        <text x="357" y="86" textAnchor="middle" fill="#E9DFC9" fontSize="11" fontFamily="monospace">require() → JUMPI</text>

        <rect x="555" y="42" width="170" height="58" rx="6" fill="#E6F2EC" stroke="#1E6B4B" strokeWidth="1.6" />
        <text x="640" y="68" textAnchor="middle" fill="#1E6B4B" fontWeight="600">Write Storage</text>
        <text x="640" y="86" textAnchor="middle" fill="#244C3B" fontSize="11" fontFamily="monospace">SSTORE</text>

        <rect x="282" y="130" width="150" height="38" rx="6" fill="#FBEAE7" stroke="#A8382B" strokeWidth="1.6" />
        <text x="357" y="153" textAnchor="middle" fill="#A8382B" fontWeight="600">Revert Transaction</text>

        <line x1="162" y1="71" x2="250" y2="71" stroke="#292F2A" strokeWidth="1.8" markerEnd="url(#fv-audit-arr)" />
        <line x1="460" y1="71" x2="550" y2="71" stroke="#292F2A" strokeWidth="1.8" markerEnd="url(#fv-audit-arr)" />
        <text x="505" y="62" textAnchor="middle" fill="#1E6B4B" fontSize="11" fontWeight="600">passes</text>
        <line x1="357" y1="100" x2="357" y2="125" stroke="#292F2A" strokeWidth="1.8" markerEnd="url(#fv-audit-arr)" />
        <text x="394" y="117" fill="#A8382B" fontSize="11" fontWeight="600">fails</text>
      </g>
    </svg>
  )
}

function ResultGrid({ cells }) {
  const lookup = (fn, opt) => cells.find((c) => c.function === fn && c.optimizer === opt)
  return (
    <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs uppercase tracking-wider text-[#292F2A] bg-[#E9DFC9] border-b border-[#C2B69A]">
            <th className="px-4 py-3 font-semibold">Critical function</th>
            <th className="px-4 py-3 font-semibold">solc optimizer</th>
            <th className="px-4 py-3 font-semibold">Honest contract (lock intact)</th>
            <th className="px-4 py-3 font-semibold">Mutant copy (lock deleted)</th>
          </tr>
        </thead>
        <tbody>
          {FUNCTIONS.flatMap((f) =>
            ['OFF', 'ON'].map((opt, i) => {
              const c = lookup(f.fn, opt)
              return (
                <tr key={f.fn + opt} className="border-b border-[#D9D0BA]">
                  {i === 0 && (
                    <td rowSpan={2} className="px-4 py-3 align-top border-r border-[#D9D0BA]">
                      <div className="font-semibold text-[#292F2A]">{f.plain}</div>
                      <div className="text-xs mono text-[#5A625B] mt-0.5">
                        {f.fn} · {f.gate}
                      </div>
                    </td>
                  )}
                  <td className="px-4 py-2.5 mono font-medium text-[#292F2A]">{opt}</td>
                  <td className="px-4 py-2.5">
                    {!c ? (
                      '—'
                    ) : c.honest_pass ? (
                      <span className="inline-flex items-center gap-1.5 font-semibold text-[#1E6B4B]">
                        <CheckIcon className="w-4 h-4" /> Every path guarded
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 font-semibold text-[#A8382B]">
                        <CrossIcon className="w-4 h-4" /> Unguarded path found
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-2.5">
                    {!c ? (
                      '—'
                    ) : c.mutant_caught ? (
                      <span className="inline-flex items-center gap-1.5 font-semibold text-[#8A5612]">
                        <CheckIcon className="w-4 h-4" /> Missing lock caught
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 font-semibold text-[#A8382B]">
                        <CrossIcon className="w-4 h-4" /> Missed mutant
                      </span>
                    )}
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
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 space-y-12">
      <PageHeader
        eyebrow="Demo Lab 05 · Compiler Safety Inspector"
        title="Are the security locks still intact after compilation?"
        tech="Optimizer-differential EVM bytecode dominator trees · mutation_test_judge.py"
      >
        Smart contracts are written in Solidity, but the blockchain executes compiled EVM bytecode. We inspect the compiled bytecode itself—both
        with the optimizer off and on—to prove every storage write passes its security gate.
      </PageHeader>

      <Analogy title="Inspecting the constructed building, not only the blueprint">
        Saving state on-chain is like boarding an aircraft, and the <span className="mono text-xs">require()</span> gate is the security
        checkpoint. Rather than trusting the architect’s sketch (Solidity source), the inspector checks the final building corridors (EVM
        bytecode) and proves every corridor to the gate passes the checkpoint.
      </Analogy>

      <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-6 flex justify-center">
        <GateDiagram />
      </div>

      <BreakFix
        broken={
          <>
            Conventional audits review Solidity source code. However, compiler optimization reorders instructions and inlines modifiers—meaning
            a flaw introduced during compilation would never appear in the source file.
          </>
        }
        fixed={
          <>
            Our inspector compiles <span className="mono text-xs">Verifier.sol</span> with <span className="mono text-xs">solc</span> (optimizer
            OFF and ON), constructs control-flow dominator trees over disassembled opcodes, and verifies mathematically that every{' '}
            <span className="mono text-xs">SSTORE</span> is dominated by its gate <span className="mono text-xs">JUMPI</span>.
          </>
        }
      />

      <Section title="Run the live bytecode audit & sabotage test" tech="POST /api/audit/run-mutation-tests · scripts/mutation_test_judge.py">
        <div className="flex flex-wrap items-center gap-3">
          <Button onClick={run} disabled={busy}>
            {busy ? <Spinner /> : <PlayIcon className="w-4 h-4" />}
            {busy ? 'Compiling & analyzing bytecode…' : 'Inspect all 3 critical functions (optimizer OFF & ON)'}
          </Button>
          {busy && <span className="text-xs text-[#5A625B]">Compiling with solc, disassembling opcodes, building dominator trees (~45–90 s)…</span>}
        </div>

        <ErrorBox error={error} />

        {result && (
          <div className="space-y-4">
            <ResultGrid cells={result.cells || []} />
            <Callout
              tone={result.passed ? 'success' : 'danger'}
              title={result.passed ? `All checks passed · missing locks caught ${caught}/${total} times` : 'Audit checks failed'}
            >
              Mutation testing deliberately deletes each <span className="mono text-xs">require()</span> check in a temporary copy of{' '}
              <span className="mono text-xs">Verifier.sol</span> and confirms the bytecode auditor flags every sabotaged mutant under both
              optimizer settings.
            </Callout>

            <div>
              <button
                type="button"
                onClick={() => setShowLog((v) => !v)}
                className="text-xs font-semibold text-[#244C3B] hover:underline cursor-pointer"
              >
                {showLog ? '▾ Hide' : '▸ Show'} raw inspector output
              </button>
              {showLog && (
                <pre className="mt-2 text-xs mono text-[#E9DFC9] bg-[#292F2A] rounded-md p-4 whitespace-pre-wrap max-h-[380px] overflow-auto">
                  {result.output}
                </pre>
              )}
            </div>
          </div>
        )}

        <Callout tone="warning" title="Honest scope boundary">
          Mutation tests delete <span className="mono text-xs">require()</span> statements explicitly rather than replaying historical Solidity
          compiler bugs, and <span className="mono text-xs">--via-ir</span> compilation is not yet supported because via-IR maps every{' '}
          <span className="mono text-xs">JUMPI</span> to the whole-contract source range.
        </Callout>
      </Section>

      <DisclosurePanel title="Technical breakdown: dominator-tree verification">
        <p>
          <span className="mono text-xs">scripts/gate_dominance.py</span> parses <span className="mono text-xs">solc</span> AST source maps
          and runtime bytecode, splits opcodes into basic blocks, computes post-entry dominators, and verifies that the gate block strictly
          dominates every target <span className="mono text-xs">SSTORE</span> block.
        </p>
      </DisclosurePanel>

      <NextStep to="/benchmarks" label="Inspect All Measured Data & Limitations">
        View the complete 175-run defense grid, gas tables, and documented project scope.
      </NextStep>
    </div>
  )
}
