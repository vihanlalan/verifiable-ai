import { useEffect, useState } from 'react'
import { api } from '../api'
import { Button, Spinner } from '../components/ui'
import { PageHeader, Section, Analogy, Callout, NextStep, Verdict, ErrorBox } from '../components/story'
import { usePaperSummary, pct } from '../lib/data'

const CLIENT_ACCOUNTS = [1, 2, 3, 4] // account 0 is the aggregator
const short = (a) => (a ? `${a.slice(0, 6)}…${a.slice(-4)}` : '')

function useAction() {
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)
  async function run(key, fn) {
    setBusy(key)
    setError(null)
    try {
      return await fn()
    } catch (e) {
      setError(e)
    } finally {
      setBusy(null)
    }
  }
  return { busy, error, run }
}

// ---------------------------------------------------------------------------
// Steps 1 + 2: live contract
// ---------------------------------------------------------------------------

function LiveContract() {
  const { busy, error, run } = useAction()
  const [chain, setChain] = useState(null)
  const [clients, setClients] = useState({}) // idx -> {address, state, gas}
  const [submissions, setSubmissions] = useState([])

  useEffect(() => {
    api
      .chainStatus()
      .then((s) => {
        setChain(s)
        if (!s.deployed) return
        const known = {}
        for (const idx of CLIENT_ACCOUNTS) {
          const addr = s.accounts?.[idx]
          if (addr && s.registered_clients?.includes(addr)) known[idx] = { address: addr, state: 'active' }
        }
        setClients(known)
      })
      .catch(() => setChain({ deployed: false }))
  }, [])

  const deploy = () =>
    run('deploy', async () => {
      const r = await api.deploy()
      setChain({ deployed: true, ...r })
      setClients({})
      setSubmissions([])
    })

  const registerAll = () =>
    run('register', async () => {
      for (const idx of CLIENT_ACCOUNTS) {
        if (clients[idx]) continue
        const r = await api.registerClient({ account_index: idx, stake_eth: 0.1 })
        setClients((c) => ({ ...c, [idx]: { address: r.client, state: r.active ? 'active' : 'inactive', gas: r.gas_used } }))
      }
    })

  async function submitProof(idx, tamper) {
    const attempt = () => api.submitUpdateWithProof({ account_index: idx, tamper })
    let r
    try {
      r = await attempt()
    } catch (e) {
      if (!String(e).includes('No SNARK proof')) throw e
      await api.prove({ seed: 1, honest: true })
      r = await attempt()
    }
    setSubmissions((s) => [{ idx, tamper, ...r }, ...s])
  }

  const slash = (idx) =>
    run(`slash${idx}`, async () => {
      const r = await api.slashClient({ account_index: idx, aggregator_index: 0, reason: 'tier2_spectral_threshold_exceeded' })
      setClients((c) => ({ ...c, [idx]: { ...c[idx], state: r.active_after ? 'active' : 'slashed', slashGas: r.gas_used } }))
    })

  const deployed = chain?.deployed
  const registered = Object.keys(clients).length === CLIENT_ACCOUNTS.length

  return (
    <div className="space-y-8">
      <Section title="Step 1: Open the court and collect deposits" tech="Deploy FedVerifyJudge + Groth16Verifier to an in-process EVM (py-evm) · registerClient">
        <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <Button onClick={deploy} disabled={!!busy}>
              {busy === 'deploy' ? <Spinner /> : deployed ? '↺ Redeploy fresh contracts' : '🚀 Deploy contracts'}
            </Button>
            {deployed ? (
              <span className="text-sm text-slate-400">
                <span className="text-emerald-400">● Live</span> · Judge <span className="mono">{short(chain.judge_address)}</span> ·
                Verifier <span className="mono">{short(chain.verifier_address)}</span>
              </span>
            ) : (
              <span className="text-sm text-slate-500">Not deployed yet</span>
            )}
          </div>

          {deployed && (
            <>
              <div className="flex items-center gap-3">
                <Button variant="ghost" onClick={registerAll} disabled={!!busy || registered}>
                  {busy === 'register' ? <Spinner /> : registered ? '✓ All 4 partners joined' : '🔒 Register 4 partners (0.1 ETH deposit each)'}
                </Button>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {CLIENT_ACCOUNTS.map((idx) => {
                  const c = clients[idx]
                  const slashed = c?.state === 'slashed'
                  return (
                    <div
                      key={idx}
                      className={`rounded-lg border p-3 ${slashed ? 'border-rose-500/50 bg-rose-500/[0.06]' : 'border-slate-700 bg-slate-900/50'}`}
                    >
                      <div className="text-sm font-medium text-slate-200">Partner {idx}{idx === 4 ? ' ⚠️' : ''}</div>
                      <div className="text-[11px] mono text-slate-500">{c ? short(c.address) : '—'}</div>
                      <div className="mt-2 text-sm">
                        {!c && <span className="text-slate-500">not joined</span>}
                        {c?.state === 'active' && <span className="text-emerald-300">0.10 ETH locked · active</span>}
                        {slashed && <span className="text-rose-300">deposit confiscated</span>}
                      </div>
                      {c?.state === 'active' && (
                        <button
                          onClick={() => slash(idx)}
                          disabled={!!busy}
                          className="mt-2 text-xs text-rose-300 hover:text-rose-200 disabled:opacity-50"
                        >
                          {busy === `slash${idx}` ? 'slashing…' : '⚡ Slash (caught by Tier 2)'}
                        </button>
                      )}
                      {slashed && <div className="text-[11px] text-slate-500 mt-1">{c.slashGas?.toLocaleString()} gas · removed from training</div>}
                    </div>
                  )
                })}
              </div>
            </>
          )}
        </div>
      </Section>

      <Section title="Step 2: Let the blockchain check the proof itself" tech="submitUpdateWithSnarkProof → on-chain Groth16 pairing check">
        <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 space-y-4">
          <p className="text-sm text-slate-400">
            The partner sends its Tier-1 deep proof to the contract. The contract runs the elliptic-curve check itself, so nobody has to
            trust the coordinator’s word. If no proof exists yet, one is generated first (this takes roughly 5–25 s).
          </p>
          <div className="flex flex-wrap gap-3">
            <Button onClick={() => run('real', () => submitProof(1, false))} disabled={!!busy || !registered}>
              {busy === 'real' ? <Spinner /> : '✅ Submit a real proof (Partner 1)'}
            </Button>
            <Button variant="danger" onClick={() => run('fake', () => submitProof(2, true))} disabled={!!busy || !registered}>
              {busy === 'fake' ? <Spinner /> : '❌ Submit a tampered proof (Partner 2)'}
            </Button>
            {!registered && deployed && <span className="text-xs text-slate-500 self-center">Register partners first</span>}
          </div>
          {submissions.map((s, i) => (
            <div key={i} className="flex flex-wrap items-center gap-3 rounded-lg bg-slate-900/60 px-4 py-3 text-sm">
              <span className="text-slate-300">Partner {s.idx} · {s.tamper ? 'tampered proof' : 'real proof'}</span>
              <Verdict ok={!s.reverted && s.status === 1} />
              <span className="text-slate-400">
                {s.reverted
                  ? 'The blockchain refused the transaction. Nothing was recorded.'
                  : `Recorded on-chain · ${s.gas_used?.toLocaleString()} gas`}
              </span>
            </div>
          ))}
        </div>
      </Section>
      <ErrorBox error={error} />
    </div>
  )
}

function SampledGroth16() {
  const { busy, error, run } = useAction()
  const [probability, setProbability] = useState(2000)
  const [result, setResult] = useState(null)

  return (
    <Section title="Sample Groth16 proofs" tech="GradientStep · commit → audit draw → proof on demand">
      <div className="space-y-3 rounded-xl border border-slate-800 bg-[#111726] p-5">
        <p className="text-sm text-slate-400">A local test chain commits one 8→4→2 SGD step before drawing an audit. A selected client generates a proof that the contract verifies against the stored commitment.</p>
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-sm text-slate-300">
            Audit probability
            <select className="rounded border border-slate-700 bg-slate-900 p-2" disabled={!!busy} value={probability} onChange={(e) => setProbability(Number(e.target.value))}>
              <option value={2000}>20% · random draw</option>
              <option value={10000}>100% · show proof path</option>
              <option value={0}>0% · show skip path</option>
            </select>
          </label>
          <Button disabled={!!busy} onClick={() => run('audit', async () => {
            setResult(null)
            setResult(await api.sampledGroth16({ probability_bps: probability }))
          })}>
            {busy ? <Spinner /> : 'Run sampled audit'}
          </Button>
        </div>
        {result && (
          <div role="status" className="space-y-1 text-sm text-slate-300">
            <p>{result.outcome === 'proof_verified' ? `Selected and verified on-chain · ${result.proof_time_s.toFixed(2)} s to prove` : 'Audit skipped · no proof generated'}</p>
            <p className="text-xs text-slate-400">
              Commit {result.commit_gas.toLocaleString()} gas · Draw {result.draw_gas.toLocaleString()} gas
              {result.response_gas != null && ` · Proof response ${result.response_gas.toLocaleString()} gas`}
            </p>
            {result.replay_rejected && (
              <p className="text-xs text-emerald-400">A second client re-committing the same statement was refused, so a proof can't be reused.</p>
            )}
          </div>
        )}
        <ErrorBox error={error} />
      </div>
    </Section>
  )
}

// Recorded BMLP model history and tamper demonstration.
function HistoryChain({ lineage }) {
  const [tampered, setTampered] = useState(null)
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 space-y-4">
      <div className="flex flex-wrap items-stretch gap-2">
        {lineage.map((e, i) => {
          const broken = tampered !== null && i > tampered
          const edited = tampered === i
          return (
            <div key={e.round} className="flex items-center gap-2">
              {i > 0 && <span className={`text-lg ${tampered !== null && i === tampered + 1 ? 'text-rose-400' : broken ? 'text-rose-400/50' : 'text-emerald-400'}`}>{tampered !== null && i === tampered + 1 ? '⛓️‍💥' : '🔗'}</span>}
              <button
                onClick={() => setTampered(edited ? null : i)}
                className={`rounded-lg border px-3 py-2 text-left transition-colors ${
                  edited ? 'border-amber-500 bg-amber-500/10' : broken ? 'border-rose-500/50 bg-rose-500/[0.06]' : 'border-slate-700 bg-slate-900/50 hover:border-slate-500'
                }`}
              >
                <div className="text-xs text-slate-400">Version {e.round}</div>
                <div className="text-sm font-semibold mono text-slate-100">{pct(edited ? e.accuracy + 0.03 : e.accuracy)}</div>
                <div className="text-[10px] mono text-slate-500">#{(edited ? 'f00d' + e.commit_hash.slice(4) : e.commit_hash).slice(0, 8)}</div>
              </button>
            </div>
          )
        })}
      </div>
      {tampered === null ? (
        <p className="text-sm text-slate-400">
          Each version’s serial number is a fingerprint (hash) of its content <i>plus the previous version’s serial number</i>. Click any
          version to see what happens if someone secretly edits it.
        </p>
      ) : (
        <Callout tone="danger" title={`Version ${lineage[tampered].round} was edited`}>
          Its fingerprint changed, so version {lineage[tampered].round + 1 <= lineage.length ? lineage[tampered].round + 1 : ''} no longer points at it,
          and every later link breaks too. To hide the edit, a forger would have to rewrite every later version and the on-chain record.
          (Illustration. The versions and fingerprints are the real recorded ones from checkpoints/full_pipeline/lineage.json.)
        </Callout>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Step 4: single-weight Merkle audit (live, needs deployed chain)
// ---------------------------------------------------------------------------

function WeightAudit() {
  const { busy, error, run } = useAction()
  const [layer, setLayer] = useState('output')
  const [index, setIndex] = useState(42)
  const [results, setResults] = useState([])
  const max = layer === 'output' ? 1279 : 16383

  const verify = (tamper) =>
    run(tamper ? 'tamper' : 'verify', async () => {
      const r = await api.verifyParam({ layer, index: Number(index), tamper })
      setResults((rs) => [{ ...r, tamper }, ...rs].slice(0, 4))
    })

  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 space-y-4">
      <p className="text-sm text-slate-400">
        Putting a million AI weights on Ethereum would cost a fortune. Instead the contract stores one tiny fingerprint (a Merkle root)
        per layer. Anyone can later prove what any <b>single</b> weight was with a short chain of hops, which is enough to settle a
        dispute.
      </p>
      <div className="flex flex-wrap items-end gap-3">
        <label className="text-sm text-slate-400">
          Layer
          <select
            value={layer}
            onChange={(e) => setLayer(e.target.value)}
            className="block mt-1 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-slate-200"
          >
            <option value="output">Output layer (1,280 weights)</option>
            <option value="hidden">Hidden layer (16,384 weights)</option>
          </select>
        </label>
        <label className="text-sm text-slate-400">
          Weight number
          <input
            type="number"
            min={0}
            max={max}
            value={index}
            onChange={(e) => setIndex(e.target.value)}
            className="block mt-1 w-32 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-slate-200 mono"
          />
        </label>
        <Button onClick={() => verify(false)} disabled={!!busy}>
          {busy === 'verify' ? <Spinner /> : 'Verify this weight on-chain'}
        </Button>
        <Button variant="danger" onClick={() => verify(true)} disabled={!!busy}>
          {busy === 'tamper' ? <Spinner /> : 'Claim a false value'}
        </Button>
      </div>
      {results.map((r, i) => (
        <div key={i} className="rounded-lg bg-slate-900/60 px-4 py-3 text-sm space-y-2">
          <div className="flex flex-wrap items-center gap-3">
            <Verdict ok={r.verified} okText="MATCHES" badText="DOES NOT MATCH" />
            <span className="text-slate-300">
              {r.layer_label}, weight #{r.index}: claimed <span className="mono">{r.claimed_value.toFixed(5)}</span>
              {r.tamper && <> (real value <span className="mono">{r.true_value.toFixed(5)}</span>)</>}
            </span>
          </div>
          <div className="flex items-center gap-1 flex-wrap">
            <span className="text-[11px] text-slate-500 mr-1">weight</span>
            {r.path.map((_, j) => (
              <span key={j} className="text-[11px] text-slate-500">
                → <span className={`inline-block w-2 h-2 rounded-full ${r.verified ? 'bg-emerald-400' : 'bg-rose-400'}`} />
              </span>
            ))}
            <span className="text-[11px] text-slate-500 ml-1">fingerprint</span>
          </div>
          <div className="text-xs text-slate-500">
            {r.path_length} hops · {r.gas_used?.toLocaleString()} gas · root <span className="mono">{r.root.slice(0, 14)}…</span>
          </div>
        </div>
      ))}
      <ErrorBox error={error} />
      {String(error || '').includes('not deployed') && <div className="text-xs text-amber-300">Deploy the contracts in step 1 first.</div>}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Cost translator (measured gas report)
// ---------------------------------------------------------------------------

const COST_ROWS = [
  { match: /^registerClient/, label: 'Join (register + deposit)' },
  { match: /^submitUpdate \(/, label: 'Submit an update' },
  { match: /^submitUpdateWithSnarkProof/, label: 'Submit an update + on-chain proof check' },
  { match: /^commitModel/, label: 'Record a new model version' },
  { match: /^verifyParameterProof\(depth=16\)/, label: 'Audit one weight (65k-weight layer)' },
  { match: /^slashClient/, label: 'Confiscate a cheater’s deposit' },
]

function CostTranslator({ gas }) {
  const [net, setNet] = useState('l2')
  const rows = COST_ROWS.map((c) => {
    const op = gas.operations.find((o) => c.match.test(o.operation))
    return op && { ...c, gas: op.gas_used, usd: net === 'l1' ? op.l1_cost_usd : op.l2_cost_usd }
  }).filter(Boolean)
  const a = gas.assumptions
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 space-y-4">
      <div className="flex gap-2">
        {[
          ['l1', 'Ethereum mainnet (L1)'],
          ['l2', 'Layer-2 rollup'],
        ].map(([k, label]) => (
          <button
            key={k}
            onClick={() => setNet(k)}
            className={`px-3 py-1.5 rounded-lg text-sm border ${net === k ? 'border-indigo-500 bg-indigo-500/15 text-indigo-100' : 'border-slate-700 text-slate-400'}`}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {rows.map((r) => (
          <div key={r.label} className="rounded-lg bg-slate-900/60 p-4">
            <div className="text-sm text-slate-400">{r.label}</div>
            <div className="text-2xl font-semibold mono text-slate-100 mt-1">${r.usd.toFixed(2)}</div>
            <div className="text-[11px] text-slate-500">{r.gas.toLocaleString()} gas (measured)</div>
          </div>
        ))}
      </div>
      <div className="text-[11px] text-slate-500">
        Gas is measured on py-evm (results/gas_report.json). Dollar figures are estimates that assume ETH = ${a.eth_usd.toLocaleString()},
        L1 gas {a.l1_gwei} gwei, L2 execution {a.l2_exec_gwei} gwei + ${a.l2_l1_data_fee_usd_per_tx} data fee per transaction. Real prices
        vary.
      </div>
    </div>
  )
}

export default function BlockchainJudge() {
  const { data } = usePaperSummary()
  return (
    <div className="space-y-12">
      <PageHeader step="Step 4 of 5 · Tier 3" title="An unbribable judge and a tamper-proof history" tech="FedVerifyJudge + Groth16Verifier on a real EVM · BMLP lineage · parameter Merkle proofs">
        Tiers 1 and 2 make decisions. Tier 3 makes those decisions public and permanent, and gives them consequences.
      </PageHeader>

      <Analogy>
        A public notary that no one can bribe. Everyone pays a deposit to join. The notary checks the paperwork itself, stamps every
        version of the shared model with a serial number, and if you’re caught cheating, you lose your deposit.
      </Analogy>

      <LiveContract />
      <SampledGroth16 />

      <Section title="Step 3: Tamper-proof version history" tech="BMLP hash chain over model commits">
        {data?.pipeline_lineage?.length ? <HistoryChain lineage={data.pipeline_lineage} /> : <div className="text-sm text-slate-500">No recorded lineage found.</div>}
      </Section>

      <Section title="Step 4: Settling a dispute about a single weight" tech="Parameter-granular Merkle proof · verifyParameterProof">
        <WeightAudit />
      </Section>

      <Section title="What does it cost?" tech="Measured gas × assumed prices">
        {data?.gas_report && <CostTranslator gas={data.gas_report} />}
        <Callout tone="info" title="Honest note">
          Verifying a full proof on Ethereum mainnet costs about ${data?.gas_report?.operations.find((o) => o.operation.startsWith('submitUpdateWithSnarkProof'))?.l1_cost_usd.toFixed(0) ?? '29'} per
          update under these assumptions. That’s too much to do for every update, so a Layer-2 rollup is the practical target. Also,
          Tier 2’s decision is currently computed off-chain and passed to the contract as a number. The contract doesn’t re-check the
          SVD math itself.
        </Callout>
      </Section>

      <NextStep to="/safety-audit" label="Step 5: The safety inspector">
        Proving the compiled contract still has every lock we wrote into it.
      </NextStep>
    </div>
  )
}
