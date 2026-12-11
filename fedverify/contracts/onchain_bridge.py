"""
fedverify/contracts/onchain_bridge.py

Phase 4 -- REAL on-chain deployment and interaction, replacing
blockchain_bridge.py's pure-Python simulation with actual EVM execution:
real transactions, real gas accounting, real contract state, via web3.py
against an in-process test chain (web3's EthereumTesterProvider, backed by
py-evm -- a real EVM implementation, not a mock).

This deploys BOTH contracts:
  FedVerifyJudge      -- the on-chain judge (client registry, submissions,
                          BMLP model lineage, slashing)
  Groth16Verifier     -- the exported SNARK verifier for GradientStep
                          proofs (fedverify/contracts/GradientStepVerifier.sol)

FedVerifyJudge now takes the deployed Groth16Verifier's address in its
constructor and exposes submitUpdateWithSnarkProof(), which performs a
real on-chain pairing-check transaction against it -- proof validity is
enforced by the EVM itself, not trusted from an off-chain report. The
original Merkle-root path (submitUpdate/verifyProof) is kept alongside it
unmodified, so Phase 3's mutation tests (which validate that exact source
text) remain untouched.

Usage:
    bridge = OnChainBridge()
    bridge.deploy()
    receipt = bridge.register_client(bridge.accounts[1], stake_wei=10**17)
    ok, gas, latency = bridge.verify_groth16_proof(pA, pB, pC, pub_signals)
"""

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

from web3 import Web3, EthereumTesterProvider

REPO_ROOT = Path(__file__).parents[2]
COMPILE_SCRIPT = REPO_ROOT / "scripts" / "compile_for_deploy.js"
JUDGE_SOL = REPO_ROOT / "fedverify" / "contracts" / "Verifier.sol"
VERIFIER_SOL = REPO_ROOT / "fedverify" / "contracts" / "GradientStepVerifier.sol"


def _compile(sol_path: Path) -> Dict:
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "out.json"
        result = subprocess.run(
            ["node", str(COMPILE_SCRIPT), str(sol_path), str(out_path)],
            capture_output=True, text=True, cwd=str(REPO_ROOT),
        )
        if result.returncode != 0:
            raise RuntimeError(f"solc compilation failed for {sol_path}:\n{result.stderr}")
        return json.loads(out_path.read_text())


class GasReport:
    """Accumulates (label, gas_used, latency_s) rows for the final report."""

    def __init__(self):
        self.rows: List[Tuple[str, int, float]] = []

    def record(self, label: str, gas_used: int, latency_s: float):
        self.rows.append((label, gas_used, latency_s))

    def print_table(self):
        print(f"\n  {'=' * 70}")
        print(f"  ON-CHAIN GAS + LATENCY REPORT")
        print(f"  {'=' * 70}")
        print(f"  {'Operation':<40} {'Gas Used':>12} {'Latency (s)':>12}")
        print(f"  {'-' * 66}")
        for label, gas, latency in self.rows:
            print(f"  {label:<40} {gas:>12,} {latency:>12.4f}")
        print(f"  {'-' * 66}")
        total_gas = sum(g for _, g, _ in self.rows)
        total_latency = sum(t for _, _, t in self.rows)
        print(f"  {'TOTAL':<40} {total_gas:>12,} {total_latency:>12.4f}")
        print(f"  {'=' * 70}\n")


class OnChainBridge:
    """
    Deploys FedVerifyJudge and Groth16Verifier to an in-process test chain
    and provides thin wrappers around every state-changing call, recording
    real gas usage and wall-clock latency for each.
    """

    def __init__(self, spectral_threshold_scaled: int = int(2.5 * 1e18), minimum_stake_wei: int = 10**17):
        self.w3 = Web3(EthereumTesterProvider())
        self.accounts = self.w3.eth.accounts
        self.spectral_threshold_scaled = spectral_threshold_scaled
        self.minimum_stake_wei = minimum_stake_wei
        self.gas_report = GasReport()

        self.judge = None
        self.judge_address = None
        self.verifier = None
        self.verifier_address = None

    # ------------------------------------------------------------------
    # Deployment
    # ------------------------------------------------------------------

    def deploy(self, deployer: str = None, *, verifier_source: Path = VERIFIER_SOL):
        deployer = deployer or self.accounts[0]

        judge_artifact = _compile(JUDGE_SOL)["FedVerifyJudge"]
        verifier_artifact = _compile(verifier_source)["Groth16Verifier"]

        # Verifier must be deployed first: FedVerifyJudge's constructor
        # takes its address so submitUpdateWithSnarkProof can call it.
        t0 = time.time()
        VerifierContract = self.w3.eth.contract(abi=verifier_artifact["abi"], bytecode=verifier_artifact["bytecode"])
        tx_hash = VerifierContract.constructor().transact({"from": deployer})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()
        self.verifier_address = receipt.contractAddress
        self.verifier = self.w3.eth.contract(address=self.verifier_address, abi=verifier_artifact["abi"])
        self.gas_report.record("Deploy Groth16Verifier", receipt.gasUsed, t1 - t0)

        t0 = time.time()
        JudgeContract = self.w3.eth.contract(abi=judge_artifact["abi"], bytecode=judge_artifact["bytecode"])
        tx_hash = JudgeContract.constructor(
            self.spectral_threshold_scaled, self.minimum_stake_wei, self.verifier_address,
        ).transact({"from": deployer})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()
        self.judge_address = receipt.contractAddress
        self.judge = self.w3.eth.contract(address=self.judge_address, abi=judge_artifact["abi"])
        self.gas_report.record("Deploy FedVerifyJudge", receipt.gasUsed, t1 - t0)

        return self.judge_address, self.verifier_address

    # ------------------------------------------------------------------
    # Groth16Verifier calls
    # ------------------------------------------------------------------

    def verify_groth16_proof(self, pA, pB, pC, pub_signals, label: str = "verifyProof (on-chain)") -> bool:
        """Calls Groth16Verifier.verifyProof as a real transaction (not a
        free `call()`) so gas usage is measured, even though verifyProof
        is a `view` function -- eth_call would report gas as an estimate,
        not actually spent; sending it as a transaction against the test
        chain gives a real gasUsed figure for the report."""
        t0 = time.time()
        tx_hash = self.verifier.functions.verifyProof(pA, pB, pC, pub_signals).transact({"from": self.accounts[0]})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()

        result = self.verifier.functions.verifyProof(pA, pB, pC, pub_signals).call()
        self.gas_report.record(label, receipt.gasUsed, t1 - t0)
        return result

    # ------------------------------------------------------------------
    # FedVerifyJudge calls
    # ------------------------------------------------------------------

    def register_client(self, client: str, stake_wei: int = None):
        stake_wei = stake_wei if stake_wei is not None else self.minimum_stake_wei
        t0 = time.time()
        tx_hash = self.judge.functions.registerClient().transact({"from": client, "value": stake_wei})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()
        self.gas_report.record(f"registerClient ({client[:10]}...)", receipt.gasUsed, t1 - t0)
        return receipt

    def submit_update(self, client: str, proof_hash: bytes, spectral_score_scaled: int,
                       weight_hash: bytes, merkle_proof: List[bytes] = None):
        merkle_proof = merkle_proof or []
        t0 = time.time()
        tx_hash = self.judge.functions.submitUpdate(
            proof_hash, spectral_score_scaled, weight_hash, merkle_proof,
        ).transact({"from": client})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()
        self.gas_report.record(f"submitUpdate ({client[:10]}...)", receipt.gasUsed, t1 - t0)
        return receipt

    def submit_update_with_snark_proof(
        self, client: str, pA, pB, pC, pub_signals: List[int],
        spectral_score_scaled: int, weight_hash: bytes,
        label: str = "submitUpdateWithSnarkProof",
    ):
        """Submits an update gated by a REAL on-chain Groth16 pairing-check
        transaction (FedVerifyJudge.submitUpdateWithSnarkProof), rather
        than the off-chain Merkle-root path submit_update() uses."""
        t0 = time.time()
        tx_hash = self.judge.functions.submitUpdateWithSnarkProof(
            pA, pB, pC, pub_signals, spectral_score_scaled, weight_hash,
        ).transact({"from": client})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()
        self.gas_report.record(f"{label} ({client[:10]}...)", receipt.gasUsed, t1 - t0)
        return receipt

    def commit_model(self, aggregator: str, merkle_root: bytes, accuracy_scaled: int, num_clients: int):
        t0 = time.time()
        tx_hash = self.judge.functions.commitModel(merkle_root, accuracy_scaled, num_clients).transact(
            {"from": aggregator}
        )
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()
        self.gas_report.record("commitModel", receipt.gasUsed, t1 - t0)
        return receipt

    def slash_client(self, aggregator: str, client: str, reason: str):
        t0 = time.time()
        tx_hash = self.judge.functions.slashClient(client, reason).transact({"from": aggregator})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()
        self.gas_report.record(f"slashClient ({client[:10]}...)", receipt.gasUsed, t1 - t0)
        return receipt

    def verify_parameter_proof_onchain(
        self, root: bytes, index: int, leaf: bytes, path: List[bytes],
        label: str = "verifyParameterProof",
    ) -> bool:
        """Calls FedVerifyJudge.verifyParameterProof as a real transaction
        (not a free call()) so gas usage is measured, same reasoning as
        verify_groth16_proof above."""
        t0 = time.time()
        tx_hash = self.judge.functions.verifyParameterProof(root, index, leaf, path).transact(
            {"from": self.accounts[0]}
        )
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        t1 = time.time()

        result = self.judge.functions.verifyParameterProof(root, index, leaf, path).call()
        self.gas_report.record(label, receipt.gasUsed, t1 - t0)
        return result

    # ------------------------------------------------------------------
    # Proof of Sampling (random Groth16 audits)
    # ------------------------------------------------------------------

    def _transact(self, fn, sender: str, label: str):
        t0 = time.time()
        tx_hash = fn.transact({"from": sender})
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        self.gas_report.record(label, receipt.gasUsed, time.time() - t0)
        return receipt

    def mine_blocks(self, n: int = 1):
        """Advance the test chain (used to make the randomness block exist
        and to move past audit deadlines)."""
        self.w3.provider.ethereum_tester.mine_blocks(n)

    def current_round(self) -> int:
        return self.judge.functions.currentRound().call()

    def set_audit_params(self, aggregator: str, probability_bps: int, window_blocks: int):
        return self._transact(
            self.judge.functions.setAuditParams(probability_bps, window_blocks),
            aggregator, "setAuditParams",
        )

    def set_round_model_commit(self, aggregator: str, w0_commit: int):
        """Publish the current round's w0Commit; sampled statements must
        start from it."""
        return self._transact(
            self.judge.functions.setRoundModelCommit(int(w0_commit)),
            aggregator, "setRoundModelCommit",
        )

    def client_stake(self, client: str) -> int:
        return self.judge.functions.clients(client).call()[2]

    def submit_update_sampled(self, client: str, pub_signals: List[int],
                              spectral_score_scaled: int, weight_hash: bytes):
        """Commit to a Groth16 public statement without posting a proof."""
        return self._transact(
            self.judge.functions.submitUpdateSampled(pub_signals, spectral_score_scaled, weight_hash),
            client, "submitUpdateSampled",
        )

    def draw_audit(self, caller: str, round_: int, client: str) -> Dict:
        receipt = self._transact(
            self.judge.functions.drawAudit(round_, client), caller, "drawAudit",
        )
        event = self.judge.events.AuditDrawn().process_receipt(receipt)[0]["args"]
        return {"selected": bool(event["selected"]), "seed": "0x" + bytes(event["seed"]).hex(),
                "gas_used": receipt.gasUsed}

    def respond_to_audit(self, client: str, round_: int, pA, pB, pC, pub_signals: List[int]):
        """Returns the receipt, or raises if the contract reverts (signals
        not the committed statement, invalid proof, deadline passed, no
        audit)."""
        return self._transact(
            self.judge.functions.respondToAudit(round_, pA, pB, pC, [int(v) for v in pub_signals]),
            client, "respondToAudit",
        )

    def slash_unanswered_audit(self, caller: str, round_: int, client: str):
        return self._transact(
            self.judge.functions.slashUnansweredAudit(round_, client), caller, "slashUnansweredAudit",
        )

    def get_sampled_commitment(self, round_: int, client: str) -> Dict:
        statement_hash, submit_block, drawn, selected, resolved, deadline = (
            self.judge.functions.getSampledCommitment(round_, client).call()
        )
        return {"statement_hash": "0x" + bytes(statement_hash).hex(), "submit_block": submit_block,
                "drawn": drawn,
                "selected": selected, "resolved": resolved, "deadline_block": deadline}

    def get_model_history_length(self) -> int:
        return self.judge.functions.getModelHistoryLength().call()

    def is_client_active(self, client: str) -> bool:
        return self.judge.functions.isClientActive(client).call()
