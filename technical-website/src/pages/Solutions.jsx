import { Link } from 'react-router-dom'
import { ArrowRightIcon, AuditLockIcon, ChainIcon, FilterIcon, ReceiptIcon } from '../components/Icons'
import { NextStep, PageHeader } from '../components/story'
import { DisclosurePanel, Tag } from '../components/ui'

const SOLUTIONS = [
  {
    id: 'tier1',
    tier: 'Tier 1 · Receipt Check',
    title: 'Fast Training Verification with zk-SNARK Escalation',
    icon: ReceiptIcon,
    demoTo: '/receipt-check',
    demoLabel: 'Open Receipt Check Demo',
    statusTag: 'Live: Tensor-SumCheck · Optional build: Groth16',
    problem:
      'Because raw training data stays private on each hospital or bank’s servers, a malicious partner can skip training entirely and submit invented numbers.',
    necessity:
      'Running a full Groth16 zk-SNARK proof on every single update took 23.36 s in our benchmark even for a tiny 8→4→2 network—too slow for routine rounds. Meanwhile, naive fast checks let a cheater declare any arbitrary rank and pass pure noise (the "rank tautology" loophole).',
    approach:
      'FedVerify splits verification into two speeds: a setup-free Tensor-SumCheck runs on every update in milliseconds, binding the allowed rank of the weight update to the declared batch size. Suspicious updates can escalate to a 91,074-constraint Poseidon-committed Groth16 circuit.',
    execution:
      'The server verifies the Fiat–Shamir sum-check rounds and polynomial opening against the submitted weights. If an update violates the rank bound (observed rank > declared batch size), it fails immediately without trusting the client’s claim.',
    outcome:
      'On the identical 8→4→2 SGD step, Tensor-SumCheck proves in 2.9 ms vs 23.36 s for Groth16, and scales to a 1M-parameter layer in 2.40 s with a ~1.8 KB core proof.',
    technical: {
      modules: 'fedverify/security/tensor_sumcheck.py · snark_prover.py · circuits/gradient_step.circom',
      details:
        'Tensor-SumCheck is NOT zero-knowledge and checks rank-bounded algebraic consistency; Groth16 IS zero-knowledge and proves exact fixed-point SGD transitions over Poseidon weight/batch commitments. Note an honest scope limit: in live multi-sample rounds where declared samples × epochs exceeds the 64–128 hidden width, the rank bound does not bind—it binds in the B=4 reference circuit and wide-layer sweep.',
    },
  },
  {
    id: 'tier2',
    tier: 'Tier 2 · Peer Filter',
    title: 'Distribution-Whitened Spectral Filtering (DW-SVD)',
    icon: FilterIcon,
    demoTo: '/peer-filter',
    demoLabel: 'Open Peer Filter Demo',
    statusTag: 'Fully Live (7-client MNIST lab + 175-run data)',
    problem:
      'A client can poison its own training labels (e.g., flipping "3" to "7") and run completely honest training math—so Tier 1 cryptographic checks pass it.',
    necessity:
      'Standard mean/standard-deviation outlier rules suffer from self-masking: a 50× scaled attacker stretches the standard deviation so its own z-score stays below 2.04. Conversely, standard SVD flags 35.6% of honest non-IID partners whose local datasets simply look different.',
    approach:
      'DW-SVD projects client updates onto the dominant singular direction of disagreement, applies a distribution-whitening heterogeneity discount to tolerate legitimate non-IID diversity, and scores outliers using Median and Median Absolute Deviation (MAD).',
    execution:
      'Updates exceeding the median/MAD threshold are dropped prior to weighted FedAvg. Each round records a deterministic SHA-256 certificate (tier2_certificate_sha256) of the exact DW-SVD scores and threshold.',
    outcome:
      'Across our 175-run EMNIST-digits grid, DW-SVD cuts false exclusions of honest heterogeneous clients from 35.6% (Standard SVD) to 7.5%, and blocks 50× scaling attacks (1.6% ASR). In the 5-round FEMNIST run, it caught the Round-5 sleeper attacker (42.15 vs 5.68 threshold) for 94.94% final accuracy.',
    technical: {
      modules: 'fedverify/security/spectral_filter.py · baseline_aggregators.py',
      details:
        'Measured trade-off: DW-SVD is intentionally optimized to protect diverse honest clients while stopping large directional/scaled attacks. Against subtle final-layer backdoors, it averaged 59.6% ± 52.7% ASR across 5 seeds, whereas Bulyan (1.8%) and Trimmed Mean (6.7%) perform much better. Tier 2 also runs off-chain on the aggregator rather than inside the EVM.',
    },
  },
  {
    id: 'tier3',
    tier: 'Tier 3 · Blockchain Judge',
    title: 'On-Chain Accountability, BMLP Lineage & Parameter Audits',
    icon: ChainIcon,
    demoTo: '/blockchain-judge',
    demoLabel: 'Open Blockchain Judge Demo',
    statusTag: 'Live py-evm Execution',
    problem:
      'A centralized coordinator can quietly alter model version logs, exclude honest partners without evidence, or let caught attackers walk away unpunished.',
    necessity:
      'Storing millions of neural-network weights on Ethereum is prohibitively expensive, and off-chain audit logs depend entirely on trusting the server operator.',
    approach:
      'FedVerifyJudge and Groth16Verifier run on an in-process EVM (py-evm). Partners stake ETH deposits via registerClient, submit updates or on-chain Groth16 pairing proofs, slash confirmed attackers via slashClient, chain model commits via BMLP, and settle single-weight disputes via Merkle proofs.',
    execution:
      'Each committed model round stores a hash of its Merkle root and the previous commit hash (BMLP). Any tampering breaks every subsequent link. Individual weights can be proved on-chain with verifyParameterProof in O(log N) hops.',
    outcome:
      'Measured py-evm gas: submitUpdateWithSnarkProof uses 387,712 gas (~$29 L1 / ~$0.14 L2); verifyParameterProof uses 29,860–45,190 gas (depth 4–16); slashClient uses 39,786 gas.',
    technical: {
      modules: 'fedverify/contracts/Verifier.sol · GradientStepVerifier.sol · onchain_bridge.py · parameter_merkle.py',
      details:
        'Dollar costs assume ETH = $3,000, L1 25 gwei, and L2 0.1 gwei + $0.02 data fee. Because L1 SNARK verification costs ~$29 per update, an L2 rollup is the intended deployment target. Note that FedVerifyJudge accepts Tier 2 spectral scores as an argument from the aggregator rather than recomputing SVD on-chain.',
    },
  },
  {
    id: 'audit',
    tier: 'Compiler Safety Inspector',
    title: 'Optimizer-Differential Bytecode Gate-Dominance Auditing',
    icon: AuditLockIcon,
    demoTo: '/safety-audit',
    demoLabel: 'Open Safety Inspector Demo',
    statusTag: 'Live solc + Mutation Suite',
    problem:
      'Smart-contract auditors normally read Solidity source code, but the blockchain executes compiled EVM bytecode produced after compiler optimization passes.',
    necessity:
      'If an optimizing compiler pass ever reordered or dropped a require() check before a storage write (SSTORE), source-level review would look completely safe while the deployed contract had an unguarded write path.',
    approach:
      'The inspector compiles Verifier.sol with solc (legacy pipeline, optimizer OFF and ON), disassembles EVM bytecode into a control-flow graph, and constructs dominator trees to prove every path from entry to critical SSTORE instructions passes through the JUMPI security gate.',
    execution:
      'To prove the auditor is not a rubber stamp, mutation_test_judge.py generates sabotaged mutants where require() gates are deliberately deleted from submitUpdate (inline require) and commitModel / slashClient (onlyAggregator modifier).',
    outcome:
      '51/51 traceability guard entries verify in Verifier.sol, and 6/6 mutation tests (3 critical functions × optimizer OFF/ON) pass: every honest build verifies and every gate-deleted mutant is caught.',
    technical: {
      modules: 'scripts/gate_dominance.py · scripts/audit_gate.py · scripts/mutation_test_judge.py',
      details:
        'Known scope boundary: mutants delete require() gates explicitly rather than replaying historical solc bugs, and --via-ir compilation is not yet supported because via-IR maps every JUMPI instruction to the whole-contract source range.',
    },
  },
]

export default function Solutions() {
  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 space-y-14">
      <PageHeader
        eyebrow="Solutions"
        title="Four coordinated defenses—from local math to compiled bytecode"
        tech="Tensor-SumCheck + Groth16 · DW-SVD · FedVerifyJudge (py-evm) · Gate-Dominance Bytecode Audit"
      >
        Each layer closes a gap that the others leave open. Explore what problem each mechanism solves, why it is necessary, and what
        happens underneath.
      </PageHeader>

      <div className="space-y-12">
        {SOLUTIONS.map((sol) => {
          const Icon = sol.icon
          return (
            <article key={sol.id} className="border border-[#C2B69A] rounded-md bg-[#EFE8D6]/45 overflow-hidden">
              <div className="bg-[#EFE8D6] border-b border-[#D9D0BA] px-6 py-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#244C3B]">
                      <Icon className="w-4 h-4" />
                      {sol.tier}
                    </span>
                    <Tag tone="neutral">{sol.statusTag}</Tag>
                  </div>
                  <h2 className="text-xl sm:text-2xl font-bold text-[#292F2A]">{sol.title}</h2>
                </div>
                <Link
                  to={sol.demoTo}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-md text-sm font-semibold bg-[#244C3B] hover:bg-[#1B3A2D] text-[#F7F4EC] shrink-0 transition-colors"
                >
                  {sol.demoLabel}
                  <ArrowRightIcon className="w-4 h-4" />
                </Link>
              </div>

              <div className="p-6 space-y-6">
                <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6 text-sm leading-relaxed">
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold uppercase tracking-wider text-[#BD684B]">1. Problem Addressed</div>
                    <p className="text-[#292F2A]">{sol.problem}</p>
                  </div>
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold uppercase tracking-wider text-[#6D5623]">2. Why It Is Necessary</div>
                    <p className="text-[#292F2A]">{sol.necessity}</p>
                  </div>
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold uppercase tracking-wider text-[#244C3B]">3. How FedVerify Approaches It</div>
                    <p className="text-[#292F2A]">{sol.approach}</p>
                  </div>
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold uppercase tracking-wider text-[#5A625B]">4. What Happens in Execution</div>
                    <p className="text-[#292F2A]">{sol.execution}</p>
                  </div>
                  <div className="md:col-span-2 bg-[#F7F4EC] border border-[#D9D0BA] rounded p-4 space-y-1.5">
                    <div className="text-xs font-semibold uppercase tracking-wider text-[#1E6B4B]">5. Measured Outcome</div>
                    <p className="text-[#292F2A]">{sol.outcome}</p>
                  </div>
                </div>

                <DisclosurePanel title="6. Technical mechanism & implementation scope" subtitle={sol.technical.modules}>
                  <p className="text-sm text-[#292F2A] leading-relaxed">{sol.technical.details}</p>
                </DisclosurePanel>
              </div>
            </article>
          )
        })}
      </div>

      <div className="grid md:grid-cols-2 gap-4">
        <NextStep to="/how-it-works" label="See How All 4 Tiers Connect">
          Follow the end-to-end data flow of a single federated training round.
        </NextStep>
        <NextStep to="/demos" label="Jump to Interactive Demonstrations">
          Run each tier live against the backend API.
        </NextStep>
      </div>
    </div>
  )
}
