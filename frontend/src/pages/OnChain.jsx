import { useEffect, useState } from 'react'
import { api } from '../api'
import { Card, Button, Badge, Stat, Spinner, Field, selectClass, inputClass } from '../components/ui'

function short(addr) {
  return addr ? `${addr.slice(0, 8)}...${addr.slice(-4)}` : ''
}

export default function OnChain() {
  const [status, setStatus] = useState(null)
  const [deploying, setDeploying] = useState(false)
  const [busy, setBusy] = useState(false)
  const [log, setLog] = useState([])
  const [gas, setGas] = useState(null)
  const [accountIndex, setAccountIndex] = useState(1)
  const [error, setError] = useState(null)

  async function refresh() {
    const s = await api.chainStatus()
    setStatus(s)
    if (s.deployed) {
      const g = await api.gasReport().catch(() => null)
      setGas(g)
    }
  }

  useEffect(() => { refresh() }, [])

  function pushLog(entry) {
    setLog((l) => [{ ...entry, t: new Date().toLocaleTimeString() }, ...l])
  }

  async function wrap(fn, label) {
    setBusy(true)
    setError(null)
    try {
      const r = await fn()
      pushLog({ label, ok: !r.reverted, detail: r })
      await refresh()
      return r
    } catch (e) {
      setError(String(e))
      pushLog({ label, ok: false, detail: { error: String(e) } })
    } finally {
      setBusy(false)
    }
  }

  async function deploy() {
    setDeploying(true)
    setError(null)
    try {
      const r = await api.deploy()
      pushLog({ label: 'Deploy contracts', ok: true, detail: r })
      await refresh()
    } catch (e) {
      setError(String(e))
    } finally {
      setDeploying(false)
    }
  }

  const deployed = status?.deployed

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">On-Chain Judge</h1>
        <p className="text-slate-400 mt-2 max-w-3xl">
          Deploys FedVerifyJudge and the exported Groth16Verifier to a real in-process EVM
          (web3.py + py-evm's EthereumTesterProvider) and drives real transactions. Gas usage is
          measured, not estimated — every call below is a signed transaction on a real chain.
        </p>
      </div>

      <Card title="Deployment">
        {!deployed ? (
          <Button onClick={deploy} disabled={deploying}>
            {deploying ? <Spinner /> : 'Deploy FedVerifyJudge + Groth16Verifier'}
          </Button>
        ) : (
          <div className="space-y-2 text-sm">
            <div className="flex gap-2 items-center">
              <Badge tone="success">DEPLOYED</Badge>
            </div>
            <div className="mono text-slate-400 text-xs">FedVerifyJudge: {status.judge_address}</div>
            <div className="mono text-slate-400 text-xs">Groth16Verifier: {status.verifier_address}</div>
            <div className="text-xs text-slate-500 mt-2">
              {status.accounts?.length} test accounts available · {status.registered_clients?.length || 0} registered
            </div>
          </div>
        )}
      </Card>

      {deployed && (
        <>
          <Card title="Client actions">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
              <Field label="Account index (0 = deployer/aggregator)">
                <select className={selectClass} value={accountIndex} onChange={(e) => setAccountIndex(Number(e.target.value))}>
                  {status.accounts.map((a, i) => (
                    <option key={a} value={i}>{i} — {short(a)}</option>
                  ))}
                </select>
              </Field>
            </div>
            <div className="flex flex-wrap gap-3">
              <Button
                variant="ghost"
                disabled={busy}
                onClick={() => wrap(() => api.registerClient({ account_index: accountIndex, stake_eth: 0.1 }), `registerClient(#${accountIndex})`)}
              >
                Register client (stake 0.1 ETH)
              </Button>
              <Button
                variant="ghost"
                disabled={busy}
                onClick={() => wrap(() => api.submitUpdate({ account_index: accountIndex, spectral_score: 1.2, is_anomalous: false }), `submitUpdate(#${accountIndex}, honest)`)}
              >
                submitUpdate (honest score)
              </Button>
              <Button
                variant="ghost"
                disabled={busy}
                onClick={() => wrap(() => api.submitUpdate({ account_index: accountIndex, is_anomalous: true }), `submitUpdate(#${accountIndex}, anomalous)`)}
              >
                submitUpdate (anomalous score)
              </Button>
              <Button
                variant="danger"
                disabled={busy}
                onClick={() => wrap(() => api.slashClient({ account_index: accountIndex, aggregator_index: 0 }), `slashClient(#${accountIndex})`)}
              >
                Slash client
              </Button>
              <Button
                variant="ghost"
                disabled={busy}
                onClick={() => wrap(() => api.commitModel({ account_index: 0, accuracy: 0.97, num_clients: 3 }), 'commitModel')}
              >
                commitModel (BMLP)
              </Button>
            </div>
          </Card>

          <Card
            title="submitUpdateWithSnarkProof"
            subtitle="Fully on-chain path: FedVerifyJudge itself calls Groth16Verifier as part of the submission transaction. Generate a proof on the SNARK Proofs page first."
          >
            <div className="flex flex-wrap gap-3">
              <Button
                disabled={busy}
                onClick={() => wrap(() => api.submitUpdateWithProof({ account_index: accountIndex, spectral_score: 1.2, tamper: false }), `submitUpdateWithSnarkProof(#${accountIndex}, honest proof)`)}
              >
                Submit with HONEST proof
              </Button>
              <Button
                variant="danger"
                disabled={busy}
                onClick={() => wrap(() => api.submitUpdateWithProof({ account_index: accountIndex, spectral_score: 1.2, tamper: true }), `submitUpdateWithSnarkProof(#${accountIndex}, TAMPERED proof)`)}
              >
                Submit with TAMPERED proof (expect revert)
              </Button>
            </div>
          </Card>

          {gas && (
            <Card title="Gas + latency report" subtitle="Every transaction executed this session">
              <div className="grid grid-cols-2 gap-4 mb-4">
                <Stat label="Total gas" value={gas.total_gas.toLocaleString()} />
                <Stat label="Total latency" value={`${gas.total_latency_s.toFixed(2)}s`} />
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-500 text-left border-b border-slate-800">
                      <th className="py-1.5 pr-4">Operation</th>
                      <th className="py-1.5 pr-4 text-right">Gas</th>
                      <th className="py-1.5 text-right">Latency (s)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {gas.rows.map((r, i) => (
                      <tr key={i} className="border-b border-slate-800/50">
                        <td className="py-1.5 pr-4 text-slate-300 mono">{r.label}</td>
                        <td className="py-1.5 pr-4 text-right text-slate-400 mono">{r.gas.toLocaleString()}</td>
                        <td className="py-1.5 text-right text-slate-400 mono">{r.latency_s.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          <Card title="Action log">
            {error && <p className="text-xs text-rose-400 mb-2">{error}</p>}
            <div className="space-y-1.5 max-h-72 overflow-y-auto">
              {log.length === 0 && <p className="text-xs text-slate-600">No actions yet.</p>}
              {log.map((entry, i) => (
                <div key={i} className="flex items-start gap-2 text-xs">
                  <span className="text-slate-600 mono">{entry.t}</span>
                  <Badge tone={entry.ok ? 'success' : 'danger'}>{entry.ok ? 'OK' : 'FAIL'}</Badge>
                  <span className="text-slate-300 mono">{entry.label}</span>
                  {entry.detail?.gas_used != null && (
                    <span className="text-slate-500">· {entry.detail.gas_used.toLocaleString()} gas</span>
                  )}
                  {entry.detail?.reverted && (
                    <span className="text-rose-400">· {entry.detail.error}</span>
                  )}
                </div>
              ))}
            </div>
          </Card>
        </>
      )}
    </div>
  )
}
