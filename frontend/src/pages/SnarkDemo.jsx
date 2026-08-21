import { useEffect, useState } from 'react'
import { api } from '../api'
import { Card, Button, Badge, Stat, Spinner, Field, selectClass, inputClass } from '../components/ui'

export default function SnarkDemo() {
  const [info, setInfo] = useState(null)
  const [honest, setHonest] = useState(true)
  const [seed, setSeed] = useState(1)
  const [scaleFactor, setScaleFactor] = useState(50)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.circuitInfo().then(setInfo).catch(() => {})
  }, [])

  async function runProve() {
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const r = await api.prove({ seed: Number(seed), honest, scale_factor: Number(scaleFactor) })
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
        <h1 className="text-2xl font-semibold text-slate-100">SNARK Proof Generator</h1>
        <p className="text-slate-400 mt-2 max-w-3xl">
          Generates a real Groth16 proof from the compiled GradientStep circuit (circom + snarkjs,
          subprocess calls to the actual toolchain) and verifies it. Choose "forged" to submit a
          claim where the reported post-training weights don't match what the circuit computes —
          witness generation fails before a proof can even be attempted.
        </p>
      </div>

      {info && (
        <Card title="Circuit parameters">
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
            <Stat label="Input dim" value={info.IN} />
            <Stat label="Hidden dim" value={info.HID} />
            <Stat label="Output dim" value={info.OUT} />
            <Stat label="Batch size" value={info.BATCH} />
            <Stat label="Constraints" value={info.constraint_count.toLocaleString()} />
          </div>
          <p className="text-xs text-slate-500 mt-4">{info.notes}</p>
        </Card>
      )}

      <Card title="Generate a proof">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-4">
          <Field label="Claim type">
            <select
              className={selectClass}
              value={honest ? 'honest' : 'forged'}
              onChange={(e) => setHonest(e.target.value === 'honest')}
            >
              <option value="honest">Honest (real computed weights)</option>
              <option value="forged">Forged (scaled/fabricated weights)</option>
            </select>
          </Field>
          <Field label="Random seed">
            <input className={inputClass} type="number" value={seed} onChange={(e) => setSeed(e.target.value)} />
          </Field>
          {!honest && (
            <Field label="Forgery scale factor">
              <input
                className={inputClass}
                type="number"
                value={scaleFactor}
                onChange={(e) => setScaleFactor(e.target.value)}
              />
            </Field>
          )}
        </div>
        <Button onClick={runProve} disabled={loading}>
          {loading ? <Spinner /> : 'Generate & verify proof'}
        </Button>
        {loading && <p className="text-xs text-slate-500 mt-3">Running circom witness generation + Groth16 proving via subprocess — typically 4-8s...</p>}
      </Card>

      {error && (
        <Card title="Request failed" className="border-rose-800">
          <pre className="text-xs text-rose-400 whitespace-pre-wrap">{error}</pre>
        </Card>
      )}

      {result && (
        <Card
          title="Result"
          subtitle={result.accepted ? 'Proof accepted' : 'Rejected'}
        >
          <div className="flex items-center gap-2 mb-4">
            <Badge tone={result.accepted ? 'success' : 'danger'}>
              {result.accepted ? 'ACCEPTED' : `REJECTED at ${result.stage}`}
            </Badge>
          </div>
          <div className="grid grid-cols-3 gap-4 mb-4">
            <Stat label="Witness gen" value={`${result.witness_time_s.toFixed(2)}s`} />
            {result.proof_time_s != null && <Stat label="Proof gen" value={`${result.proof_time_s.toFixed(2)}s`} />}
            {result.verify_time_s != null && <Stat label="Verify" value={`${result.verify_time_s.toFixed(3)}s`} />}
          </div>
          <p className="text-sm text-slate-400 whitespace-pre-wrap mb-4">{result.message}</p>
          {result.public_signals && (
            <details>
              <summary className="text-xs text-slate-500 cursor-pointer">Public signals (batchRoot, w0Commit, w1Commit, lr)</summary>
              <pre className="text-xs mono text-slate-500 mt-2 overflow-x-auto">{JSON.stringify(result.public_signals, null, 2)}</pre>
            </details>
          )}
        </Card>
      )}
    </div>
  )
}
