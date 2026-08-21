import { useState } from 'react'
import { api } from '../api'
import { Card, Button, Badge, Spinner } from '../components/ui'

export default function Audit() {
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  async function run() {
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const r = await api.runMutationTests()
      setResult(r)
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">Contract Traceability & Mutation Testing</h1>
        <p className="text-slate-400 mt-2 max-w-3xl">
          Runs scripts/mutation_test_judge.py live: compiles FedVerifyJudge's real Solidity source,
          performs dominator-tree gate-dominance analysis over the disassembled EVM bytecode for
          each security-critical function, then re-runs the same analysis against mutants with the
          security check stripped out — confirming the tool actually detects the regression rather
          than trivially passing everything.
        </p>
      </div>

      <Card title="Security-critical functions covered">
        <ul className="text-sm text-slate-400 space-y-1.5 list-disc list-inside">
          <li><span className="mono text-slate-300">submitUpdate</span> — inline <span className="mono">require()</span> gate on ZK proof validity</li>
          <li><span className="mono text-slate-300">commitModel</span> — gated by the <span className="mono">onlyAggregator</span> modifier</li>
          <li><span className="mono text-slate-300">slashClient</span> — gated by the <span className="mono">onlyAggregator</span> modifier</li>
        </ul>
      </Card>

      <Card title="Run audit">
        <Button onClick={run} disabled={loading}>
          {loading ? <Spinner /> : 'Run mutation test suite'}
        </Button>
        {loading && <p className="text-xs text-slate-500 mt-3">Compiling with solc, disassembling EVM bytecode, building CFGs and dominator trees for honest + mutated contracts...</p>}
      </Card>

      {error && (
        <Card title="Request failed" className="border-rose-800">
          <pre className="text-xs text-rose-400 whitespace-pre-wrap">{error}</pre>
        </Card>
      )}

      {result && (
        <Card title="Result">
          <div className="mb-4">
            <Badge tone={result.passed ? 'success' : 'danger'}>
              {result.passed ? 'ALL MUTATION TESTS PASSED' : 'SOME TESTS FAILED'}
            </Badge>
          </div>
          <pre className="text-xs mono text-slate-400 whitespace-pre-wrap bg-slate-950/60 rounded-lg p-4 overflow-x-auto max-h-[500px]">
            {result.output}
          </pre>
        </Card>
      )}
    </div>
  )
}
