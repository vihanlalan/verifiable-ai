import { useEffect, useState } from 'react'
import { api } from '../api'
import { AlertIcon, ChainIcon, CheckIcon, CrossIcon, PlayIcon } from '../components/Icons'
import { Analogy, Callout, ErrorBox, NextStep, PageHeader, Section, Verdict } from '../components/story'
import { Button, DisclosurePanel, Spinner, Tag } from '../components/ui'
import { pct, usePaperSummary } from '../lib/data'

const CLIENT_ACCOUNTS = [1, 2, 3, 4]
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

function LiveContract() {
  const { busy, error, run } = useAction()
  const [chain, setChain] = useState(null)
  const [clients, setClients] = useState({})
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
    setSubmissions((s) => [{ idx, tamper, kind: 'snark', ...r }, ...s])
  }

  async function submitStandardUpdate(idx, anomalous) {
    const r = await api.submitUpdate({ account_index: idx, is_anomalous: anomalous })
    setSubmissions((s) => [{ idx, tamper: anomalous, kind: 'standard', ...r }, ...s])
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
      <Section
        title="Step 1: Open the court and lock partner deposits"
        tech="Deploy FedVerifyJudge + Groth16Verifier to py-evm · registerClient · slashClient"
      >
        <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-5 space-y-5">
          <div className="flex flex-wrap items-center gap-3">
            <Button onClick={deploy} disabled={!!busy}>
              {busy === 'deploy' ? <Spinner /> : <PlayIcon className="w-4 h-4" />}
              {deployed ? 'Redeploy fresh contracts' : 'Deploy contracts on py-evm'}
            </Button>
            {deployed ? (
              <span className="text-xs sm:text-sm text-[#292F2A] flex items-center gap-2 flex-wrap">
                <Tag tone="success">Live on py-evm</Tag>
                <span>
                  Judge <span className="mono text-xs">{short(chain.judge_address)}</span> · Verifier{' '}
                  <span className="mono text-xs">{short(chain.verifier_address)}</span>
                </span>
              </span>
            ) : (
              <span className="text-sm text-[#5A625B]">Not deployed yet—click Deploy to initialize the EVM test chain.</span>
            )}
          </div>

          {deployed && (
            <>
              <div className="flex flex-wrap items-center gap-3 pt-2 border-t border-[#D9D0BA]">
                <Button variant="secondary" onClick={registerAll} disabled={!!busy || registered}>
                  {busy === 'register' ? <Spinner /> : registered ? 'All 4 partners staked' : 'Register 4 partners (0.1 ETH stake each)'}
                </Button>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {CLIENT_ACCOUNTS.map((idx) => {
                  const c = clients[idx]
                  const slashed = c?.state === 'slashed'
                  return (
                    <div
                      key={idx}
                      className={`rounded-md border p-3.5 space-y-2 ${
                        slashed ? 'border-[#A8382B]/50 bg-[#FBEAE7]' : 'border-[#C2B69A] bg-[#F7F4EC]'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-bold text-[#292F2A]">Partner {idx}</span>
                        {idx === 4 && <Tag tone="terracotta">Sleeper role</Tag>}
                      </div>
                      <div className="text-xs mono text-[#5A625B]">{c ? short(c.address) : 'unregistered'}</div>
                      <div className="text-xs font-medium">
                        {!c && <span className="text-[#5A625B]">Not joined</span>}
                        {c?.state === 'active' && <span className="text-[#1E6B4B]">0.10 ETH staked · active</span>}
                        {slashed && <span className="text-[#A8382B]">Deposit confiscated (slashed)</span>}
                      </div>
                      {c?.state === 'active' && (
                        <button
                          type="button"
                          onClick={() => slash(idx)}
                          disabled={!!busy}
                          className="text-xs font-semibold text-[#A8382B] hover:underline disabled:opacity-50 cursor-pointer"
                        >
                          {busy === `slash${idx}` ? 'Slashing…' : 'Slash partner →'}
                        </button>
                      )}
                      {slashed && (
                        <div className="text-[11px] mono text-[#5A625B]">{c.slashGas?.toLocaleString()} gas · removed</div>
                      )}
                    </div>
                  )
                })}
              </div>
            </>
          )}
        </div>
      </Section>

      <Section
        title="Step 2: Record updates and verify proofs inside the EVM"
        tech="submitUpdate (Merkle/hash) · submitUpdateWithSnarkProof (on-chain Groth16 pairing)"
      >
        <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-5 space-y-4">
          <p className="text-sm text-[#292F2A] leading-relaxed">
            Partners submit updates directly to <span className="mono text-xs">FedVerifyJudge</span>. You can test both standard update
            recording and on-chain Groth16 proof verification (which requires compiled <span className="mono text-xs">circuits/build/</span>{' '}
            artifacts).
          </p>
          <div className="flex flex-wrap gap-2.5">
            <Button variant="secondary" onClick={() => run('std', () => submitStandardUpdate(1, false))} disabled={!!busy || !registered}>
              {busy === 'std' ? <Spinner /> : 'Record update (Partner 1)'}
            </Button>
            <Button onClick={() => run('real', () => submitProof(1, false))} disabled={!!busy || !registered}>
              {busy === 'real' ? <Spinner /> : 'Submit real SNARK proof (Partner 1)'}
            </Button>
            <Button variant="danger" onClick={() => run('fake', () => submitProof(2, true))} disabled={!!busy || !registered}>
              {busy === 'fake' ? <Spinner /> : 'Submit tampered SNARK proof (Partner 2)'}
            </Button>
            {!registered && deployed && <span className="text-xs text-[#5A625B] self-center">Register the 4 partners first.</span>}
          </div>

          {submissions.map((s, i) => (
            <div
              key={i}
              className="flex flex-wrap items-center gap-3 rounded bg-[#F7F4EC] border border-[#D9D0BA] px-4 py-3 text-sm"
            >
              <span className="font-medium text-[#292F2A]">
                Partner {s.idx} · {s.kind === 'standard' ? 'standard update' : s.tamper ? 'tampered SNARK proof' : 'real SNARK proof'}
              </span>
              <Verdict ok={!s.reverted && s.status === 1} />
              <span className="text-[#5A625B]">
                {s.reverted
                  ? 'EVM reverted the transaction—nothing recorded.'
                  : `Confirmed on-chain · ${s.gas_used?.toLocaleString()} gas`}
              </span>
            </div>
          ))}
        </div>
      </Section>

      <ErrorBox error={error} />
    </div>
  )
}

function HistoryChain({ lineage }) {
  const [tampered, setTampered] = useState(null)
  return (
    <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-sm font-medium text-[#292F2A]">Click any version to simulate retroactive tampering</div>
        <Tag tone="neutral">Recorded · checkpoints/full_pipeline/lineage.json</Tag>
      </div>

      <div className="flex flex-wrap items-stretch gap-2">
        {lineage.map((e, i) => {
          const broken = tampered !== null && i > tampered
          const edited = tampered === i
          return (
            <div key={e.round} className="flex items-center gap-2">
              {i > 0 && (
                <span
                  className={`inline-flex items-center justify-center ${
                    tampered !== null && i >= tampered + 1 ? 'text-[#A8382B]' : 'text-[#244C3B]'
                  }`}
                  title={tampered !== null && i >= tampered + 1 ? 'Broken link' : 'Valid hash link'}
                >
                  {tampered !== null && i === tampered + 1 ? <CrossIcon className="w-4 h-4" /> : <ChainIcon className="w-4 h-4" />}
                </span>
              )}
              <button
                type="button"
                onClick={() => setTampered(edited ? null : i)}
                className={`rounded-md border px-3.5 py-2.5 text-left transition-colors cursor-pointer ${
                  edited
                    ? 'border-[#B69A59] bg-[#FBF3E2]'
                    : broken
                      ? 'border-[#A8382B]/50 bg-[#FBEAE7]'
                      : 'border-[#C2B69A] bg-[#F7F4EC] hover:border-[#244C3B]'
                }`}
              >
                <div className="text-xs text-[#5A625B]">Version {e.round}</div>
                <div className="text-sm font-bold mono text-[#292F2A]">{pct(edited ? e.accuracy + 0.03 : e.accuracy, 2)}</div>
                <div className="text-[11px] mono text-[#5A625B]">
                  #{(edited ? 'f00d' + e.commit_hash.slice(4) : e.commit_hash).slice(0, 8)}
                </div>
              </button>
            </div>
          )
        })}
      </div>

      {tampered === null ? (
        <p className="text-sm text-[#5A625B]">
          Each commit hash depends on the model root <em>plus the previous commit hash</em>. Click any version above to inspect what happens
          when someone alters an older record.
        </p>
      ) : (
        <Callout tone="danger" title={`Version ${lineage[tampered].round} was altered (tamper illustration)`}>
          Changing Version {lineage[tampered].round} alters its fingerprint, so{' '}
          {lineage[tampered].round + 1 <= lineage.length
            ? `Version ${lineage[tampered].round + 1} and every subsequent link no longer match.`
            : 'the chain tip no longer matches the recorded hash.'}{' '}
          Forging history requires rewriting every subsequent commit and the on-chain ledger simultaneously.
        </Callout>
      )}
    </div>
  )
}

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
    <div className="border border-[#C2B69A] bg-[#EFE8D6]/50 rounded-md p-5 space-y-4">
      <p className="text-sm text-[#292F2A] leading-relaxed">
        Storing millions of neural weights on-chain is prohibitively expensive. Instead, the contract stores one 32-byte Merkle root per layer.
        Anyone can dispute or verify a <strong>single weight</strong> on-chain in <span className="mono text-xs">O(log N)</span> hashing hops.
      </p>

      <div className="flex flex-wrap items-end gap-3">
        <label className="text-xs font-semibold uppercase tracking-wider text-[#5A625B]">
          Layer
          <select
            value={layer}
            onChange={(e) => setLayer(e.target.value)}
            className="block mt-1 bg-[#F7F4EC] border border-[#C2B69A] rounded px-3 py-2 text-sm text-[#292F2A]"
          >
            <option value="output">Output layer (1,280 weights)</option>
            <option value="hidden">Hidden layer (16,384 weights)</option>
          </select>
        </label>
        <label className="text-xs font-semibold uppercase tracking-wider text-[#5A625B]">
          Weight index (0–{max})
          <input
            type="number"
            min={0}
            max={max}
            value={index}
            onChange={(e) => setIndex(e.target.value)}
            className="block mt-1 w-36 bg-[#F7F4EC] border border-[#C2B69A] rounded px-3 py-2 text-sm text-[#292F2A] mono"
          />
        </label>
        <Button onClick={() => verify(false)} disabled={!!busy}>
          {busy === 'verify' ? <Spinner /> : <CheckIcon className="w-4 h-4" />}
          Verify weight on-chain
        </Button>
        <Button variant="danger" onClick={() => verify(true)} disabled={!!busy}>
          {busy === 'tamper' ? <Spinner /> : <CrossIcon className="w-4 h-4" />}
          Claim a forged value
        </Button>
      </div>

      {results.map((r, i) => (
        <div key={i} className="rounded bg-[#F7F4EC] border border-[#D9D0BA] px-4 py-3 text-sm space-y-2">
          <div className="flex flex-wrap items-center gap-3">
            <Verdict ok={r.verified} okText="MATCHES ON-CHAIN ROOT" badText="MISMATCH REJECTED" />
            <span className="text-[#292F2A]">
              {r.layer_label}, weight #{r.index}: claimed <span className="mono font-semibold">{r.claimed_value.toFixed(5)}</span>
              {r.tamper && (
                <>
                  {' '}
                  (true value <span className="mono">{r.true_value.toFixed(5)}</span>)
                </>
              )}
            </span>
          </div>
          <div className="flex items-center gap-1.5 flex-wrap text-xs text-[#5A625B]">
            <span>Merkle path:</span>
            <span>leaf</span>
            {r.path.map((_, j) => (
              <span key={j} className="inline-flex items-center gap-1">
                <span>→</span>
                <span className={`inline-block w-2 h-2 rounded-full ${r.verified ? 'bg-[#1E6B4B]' : 'bg-[#A8382B]'}`} />
              </span>
            ))}
            <span>root</span>
            <span className="ml-2 mono">
              ({r.path_length} hops · {r.gas_used?.toLocaleString()} gas · {r.root.slice(0, 14)}…)
            </span>
          </div>
        </div>
      ))}

      <ErrorBox error={error} />
      {String(error || '').includes('not deployed') && (
        <div className="flex items-center gap-2 text-xs font-medium text-[#8A5612]">
          <AlertIcon className="w-4 h-4" />
          Deploy the contracts in Step 1 above first.
        </div>
      )}
    </div>
  )
}

const COST_ROWS = [
  { match: /^registerClient/, label: 'Register & lock ETH stake' },
  { match: /^submitUpdate \(/, label: 'Submit standard update' },
  { match: /^submitUpdateWithSnarkProof/, label: 'Submit update + on-chain Groth16 check' },
  { match: /^commitModel/, label: 'Commit versioned model root (BMLP)' },
  { match: /^verifyParameterProof\(depth=16\)/, label: 'Audit single weight (65k-weight layer)' },
  { match: /^slashClient/, label: 'Confiscate cheater deposit' },
]

function CostTranslator({ gas }) {
  const [net, setNet] = useState('l2')
  const rows = COST_ROWS.map((c) => {
    const op = gas.operations.find((o) => c.match.test(o.operation))
    return op && { ...c, gas: op.gas_used, usd: net === 'l1' ? op.l1_cost_usd : op.l2_cost_usd }
  }).filter(Boolean)
  const a = gas.assumptions

  return (
    <div className="border border-[#C2B69A] bg-[#F7F4EC] rounded-md p-5 space-y-4">
      <div className="flex flex-wrap gap-2">
        {[
          ['l2', 'Layer-2 rollup (target)'],
          ['l1', 'Ethereum mainnet (L1)'],
        ].map(([k, label]) => (
          <button
            key={k}
            type="button"
            onClick={() => setNet(k)}
            className={`px-3.5 py-1.5 rounded text-sm font-medium border cursor-pointer ${
              net === k ? 'border-[#244C3B] bg-[#244C3B] text-[#F7F4EC]' : 'border-[#C2B69A] bg-[#EFE8D6]/50 text-[#292F2A]'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {rows.map((r) => (
          <div key={r.label} className="border border-[#D9D0BA] bg-[#EFE8D6]/45 rounded p-4">
            <div className="text-xs font-medium text-[#5A625B]">{r.label}</div>
            <div className="text-2xl font-bold mono text-[#292F2A] mt-1">${r.usd.toFixed(net === 'l2' ? 3 : 2)}</div>
            <div className="text-[11px] mono text-[#5A625B] mt-0.5">{r.gas.toLocaleString()} gas</div>
          </div>
        ))}
      </div>

      <div className="text-xs text-[#5A625B]">
        Gas measured on <span className="mono">py-evm</span> (<span className="mono">results/gas_report.json</span>). USD estimates assume ETH
        = ${a.eth_usd.toLocaleString()}, L1 {a.l1_gwei} gwei, L2 {a.l2_exec_gwei} gwei + ${a.l2_l1_data_fee_usd_per_tx} data fee per tx.
      </div>
    </div>
  )
}

export default function BlockchainJudge() {
  const { data } = usePaperSummary()
  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 space-y-12">
      <PageHeader
        eyebrow="Demo Lab 04 · Tier 3 Blockchain Judge"
        title="An unbribable judge and tamper-proof version history"
        tech="FedVerifyJudge.sol · Groth16Verifier.sol · py-evm · BMLP · ParameterMerkle"
      >
        Tiers 1 and 2 decide which updates belong in the model. Tier 3 locks those decisions onto an Ethereum VM with financial stakes,
        hash-linked history, and single-weight dispute proofs.
      </PageHeader>

      <Analogy title="A public notary with refundable security deposits">
        Everyone posts a refundable deposit before training begins. The contract verifies proofs itself, stamps every approved model version
        with a serial number linked to the previous one, and confiscates the deposit of any caught cheater.
      </Analogy>

      <LiveContract />

      <Section title="Step 3: Tamper-proof model lineage" tech="BMLP hash chain">
        {data?.pipeline_lineage?.length ? (
          <HistoryChain lineage={data.pipeline_lineage} />
        ) : (
          <div className="text-sm text-[#5A625B]">No recorded lineage found.</div>
        )}
      </Section>

      <Section title="Step 4: Settle a single-weight dispute" tech="verifyParameterProof on py-evm">
        <WeightAudit />
      </Section>

      <Section title="On-chain gas & cost translation" tech="Measured gas × L1/L2 fee assumptions">
        {data?.gas_report && <CostTranslator gas={data.gas_report} />}
        <Callout tone="info" title="Practical deployment note">
          Full on-chain Groth16 verification costs ~${data?.gas_report?.operations.find((o) => o.operation.startsWith('submitUpdateWithSnarkProof'))?.l1_cost_usd.toFixed(0) ?? '29'}{' '}
          on Ethereum L1 under our assumptions, making a Layer-2 rollup (~$0.14) the practical deployment target. Note also that Tier 2
          spectral scores are currently computed off-chain and passed as an argument rather than re-computed inside the EVM.
        </Callout>
      </Section>

      <DisclosurePanel title="Technical breakdown: contracts and EVM bridge">
        <p>
          <span className="mono text-xs">fedverify/contracts/onchain_bridge.py</span> compiles{' '}
          <span className="mono text-xs">Verifier.sol</span> and <span className="mono text-xs">GradientStepVerifier.sol</span> using{' '}
          <span className="mono text-xs">solc</span> and deploys them onto <span className="mono text-xs">EthereumTesterProvider</span>{' '}
          (<span className="mono text-xs">py-evm</span>). <span className="mono text-xs">parameter_merkle.py</span> constructs balanced binary
          Merkle trees over flattened PyTorch layer weights.
        </p>
      </DisclosurePanel>

      <NextStep to="/safety-audit" label="Lab 05: Compiler Safety Inspector">
        Verify that the compiled EVM bytecode itself still enforces every security gate.
      </NextStep>
    </div>
  )
}
