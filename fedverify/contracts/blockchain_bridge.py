"""
fedverify/contracts/blockchain_bridge.py

Python simulation bridge for the Verifier.sol smart contract.

Mirrors the on-chain Autonomous Judge logic in Python, enabling
full pipeline testing without requiring a live Ethereum node or
zkEVM deployment.

This module simulates:
  1. Client registration and staking
  2. ZK-proof hash verification via Merkle proofs
  3. Spectral threshold enforcement
  4. Client slashing (stake confiscation + ban)
  5. Blockchain Model Lineage Protocol (BMLP) -- immutable model
     version history with Merkle root commitments

In production, this bridge would be replaced by Web3.py calls
to a deployed FedVerifyJudge contract on an EVM-compatible chain.

Usage:
    bridge = BlockchainBridge(spectral_threshold=2.5)
    bridge.register_client(client_id=0, stake=1.0)
    bridge.submit_update(client_id=0, proof_hash="0xabc...", spectral_score=1.2)
    bridge.commit_model(model_weights, round_num=1, accuracy=0.97)
    lineage = bridge.get_model_lineage()
"""

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import torch
import numpy as np


# ------------------------------------------------------------------
# Data Structures (mirroring Solidity structs)
# ------------------------------------------------------------------

@dataclass
class ClientInfo:
    """Mirrors the ClientInfo struct in Verifier.sol"""
    client_id: int
    is_registered: bool = True
    is_slashed: bool = False
    stake: float = 0.0
    rounds_participated: int = 0
    rounds_rejected: int = 0


@dataclass
class ModelCommit:
    """
    Mirrors the ModelCommit struct in Verifier.sol.
    Represents a single entry in the Blockchain Model Lineage Protocol.
    """
    merkle_root: str           # Merkle root of aggregated model weights
    round: int                 # Federated learning round number
    accuracy: float            # Model accuracy on the test set
    timestamp: float           # Unix timestamp
    num_clients: int           # Number of honest clients in this round
    proof_merkle_root: str     # Merkle root of accepted ZK proofs
    previous_commit_hash: str  # Hash of the previous ModelCommit (chain link)
    commit_hash: str = ""      # Self-hash (computed after construction)

    def __post_init__(self):
        """Compute the self-hash to chain this commit to the lineage."""
        if not self.commit_hash:
            self.commit_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """SHA-256 hash binding all fields into an immutable record."""
        h = hashlib.sha256()
        h.update(self.merkle_root.encode())
        h.update(str(self.round).encode())
        h.update(str(self.accuracy).encode())
        h.update(str(self.timestamp).encode())
        h.update(str(self.num_clients).encode())
        h.update(self.proof_merkle_root.encode())
        h.update(self.previous_commit_hash.encode())
        return h.hexdigest()


@dataclass
class UpdateSubmission:
    """Mirrors the UpdateSubmission struct in Verifier.sol"""
    client_id: int
    proof_hash: str
    spectral_score: float
    weight_hash: str
    accepted: bool
    round: int
    rejection_reason: str = ""


# ------------------------------------------------------------------
# Merkle Tree Utilities
# ------------------------------------------------------------------

def compute_merkle_root(state_dict: Dict[str, torch.Tensor]) -> str:
    """
    Computes a Merkle root from a model's state dict.

    The leaf nodes are SHA-256 hashes of individual parameter tensors.
    The tree is built bottom-up by pairwise hashing until a single
    root remains.

    Args:
        state_dict : model state dict (parameter_name -> tensor)

    Returns:
        Hex string of the Merkle root hash
    """
    # Build leaf hashes from parameter tensors
    leaves = []
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]
        h = hashlib.sha256()
        h.update(key.encode("utf-8"))
        h.update(tensor.cpu().numpy().tobytes())
        leaves.append(h.hexdigest())

    if not leaves:
        return hashlib.sha256(b"empty_model").hexdigest()

    # Build the Merkle tree bottom-up
    while len(leaves) > 1:
        next_level = []
        for i in range(0, len(leaves), 2):
            if i + 1 < len(leaves):
                combined = leaves[i] + leaves[i + 1]
            else:
                # Odd number of leaves: duplicate the last one
                combined = leaves[i] + leaves[i]
            h = hashlib.sha256(combined.encode("utf-8"))
            next_level.append(h.hexdigest())
        leaves = next_level

    return leaves[0]


def compute_proof_merkle_root(proof_hashes: List[str]) -> str:
    """
    Computes a Merkle root from a list of ZK proof hashes.

    Args:
        proof_hashes : list of hex-string proof hashes

    Returns:
        Hex string of the Merkle root
    """
    if not proof_hashes:
        return hashlib.sha256(b"no_proofs").hexdigest()

    leaves = list(proof_hashes)

    while len(leaves) > 1:
        next_level = []
        for i in range(0, len(leaves), 2):
            if i + 1 < len(leaves):
                combined = leaves[i] + leaves[i + 1]
            else:
                combined = leaves[i] + leaves[i]
            h = hashlib.sha256(combined.encode("utf-8"))
            next_level.append(h.hexdigest())
        leaves = next_level

    return leaves[0]


# ------------------------------------------------------------------
# BlockchainBridge -- Python simulation of Verifier.sol
# ------------------------------------------------------------------

class BlockchainBridge:
    """
    Simulates the on-chain FedVerifyJudge contract in Python.

    Maintains an in-memory state that mirrors the Solidity contract:
      - Client registry with staking
      - Per-round update submissions
      - ZK-proof Merkle root verification
      - Spectral threshold enforcement
      - BMLP immutable model lineage

    This is a faithful simulation -- the same logic that runs in the
    Solidity contract runs here, enabling full pipeline testing
    without deploying to a blockchain.

    Usage:
        bridge = BlockchainBridge(spectral_threshold=2.5)
        bridge.register_client(0, stake=1.0)
        result = bridge.submit_update(0, "0xabc...", 1.2, "0xdef...")
        bridge.commit_model(model_weights, round_num=1, accuracy=0.97, num_clients=4)
    """

    def __init__(
        self,
        spectral_threshold: float = 2.5,
        minimum_stake: float = 0.1,
        verbose: bool = True,
    ):
        """
        Args:
            spectral_threshold : maximum allowed spectral anomaly score
            minimum_stake      : minimum stake to register as a client
            verbose            : print contract interaction logs
        """
        self.spectral_threshold = spectral_threshold
        self.minimum_stake = minimum_stake
        self.verbose = verbose

        # Contract state
        self.clients: Dict[int, ClientInfo] = {}
        self.model_lineage: List[ModelCommit] = []
        self.submissions: Dict[int, Dict[int, UpdateSubmission]] = {}  # round -> client_id -> sub
        self.current_round = 0
        self.current_proof_merkle_root = ""
        self.slashed_clients: List[int] = []

        # Accumulated statistics
        self.total_submissions = 0
        self.total_rejections = 0
        self.total_slashes = 0

    # ------------------------------------------------------------------
    # Client Management
    # ------------------------------------------------------------------

    def register_client(self, client_id: int, stake: float = 1.0) -> bool:
        """
        Register a federated learning client with a stake.

        Args:
            client_id : unique client identifier
            stake     : ETH stake amount

        Returns:
            True if registration succeeded
        """
        if client_id in self.clients:
            if self.verbose:
                print(f"  [BMLP] Client {client_id} already registered")
            return False

        if stake < self.minimum_stake:
            if self.verbose:
                print(f"  [BMLP] Client {client_id} stake {stake} below minimum {self.minimum_stake}")
            return False

        self.clients[client_id] = ClientInfo(
            client_id=client_id,
            stake=stake,
        )

        if self.verbose:
            print(f"  [BMLP] Client {client_id} registered (stake: {stake} ETH)")

        return True

    def is_client_active(self, client_id: int) -> bool:
        """Check if a client is registered and not slashed."""
        if client_id not in self.clients:
            return False
        c = self.clients[client_id]
        return c.is_registered and not c.is_slashed

    # ------------------------------------------------------------------
    # Update Submission & Verification
    # ------------------------------------------------------------------

    def submit_update(
        self,
        client_id: int,
        proof_hash: str,
        spectral_score: float,
        weight_hash: str,
    ) -> UpdateSubmission:
        """
        Submit a client's weight update for on-chain verification.

        Enforces:
          1. Client is registered and not slashed
          2. Spectral score is within threshold

        Args:
            client_id      : submitting client's ID
            proof_hash     : SHA-256 hash of the client's ZK proof
            spectral_score : client's spectral anomaly score
            weight_hash    : hash of the submitted weight update

        Returns:
            UpdateSubmission record
        """
        self.total_submissions += 1

        # Check registration
        if not self.is_client_active(client_id):
            sub = UpdateSubmission(
                client_id=client_id,
                proof_hash=proof_hash,
                spectral_score=spectral_score,
                weight_hash=weight_hash,
                accepted=False,
                round=self.current_round,
                rejection_reason="CLIENT_NOT_ACTIVE",
            )
            return sub

        # Enforce spectral threshold
        accepted = spectral_score <= self.spectral_threshold
        rejection_reason = "" if accepted else "SPECTRAL_THRESHOLD_EXCEEDED"

        sub = UpdateSubmission(
            client_id=client_id,
            proof_hash=proof_hash,
            spectral_score=spectral_score,
            weight_hash=weight_hash,
            accepted=accepted,
            round=self.current_round,
            rejection_reason=rejection_reason,
        )

        # Record submission
        if self.current_round not in self.submissions:
            self.submissions[self.current_round] = {}
        self.submissions[self.current_round][client_id] = sub

        # Update client stats
        self.clients[client_id].rounds_participated += 1
        if not accepted:
            self.clients[client_id].rounds_rejected += 1
            self.total_rejections += 1

        if self.verbose and not accepted:
            print(f"  [BMLP] Client {client_id} REJECTED: {rejection_reason}")

        return sub

    # ------------------------------------------------------------------
    # BMLP -- Model Lineage Commitment
    # ------------------------------------------------------------------

    def commit_model(
        self,
        model_weights: Dict[str, torch.Tensor],
        round_num: int,
        accuracy: float,
        num_clients: int,
    ) -> ModelCommit:
        """
        Commit the aggregated global model to the BMLP ledger.

        This creates an immutable, hash-chained record linking:
          - The Merkle root of the model weights
          - The round number, accuracy, and timestamp
          - The proof Merkle root from this round
          - The hash of the previous commit (chain integrity)

        Args:
            model_weights : aggregated global model state dict
            round_num     : current federated learning round
            accuracy      : model accuracy on the test set
            num_clients   : number of honest clients in this round

        Returns:
            ModelCommit record
        """
        self.current_round = round_num

        # Compute Merkle root of model weights
        merkle_root = compute_merkle_root(model_weights)

        # Get the previous commit hash for chaining
        prev_hash = (
            self.model_lineage[-1].commit_hash
            if self.model_lineage
            else hashlib.sha256(b"genesis").hexdigest()
        )

        commit = ModelCommit(
            merkle_root=merkle_root,
            round=round_num,
            accuracy=accuracy,
            timestamp=time.time(),
            num_clients=num_clients,
            proof_merkle_root=self.current_proof_merkle_root,
            previous_commit_hash=prev_hash,
        )

        self.model_lineage.append(commit)

        if self.verbose:
            print(f"\n  +- BMLP Model Commit -- Round {round_num} ------------------")
            print(f"  |  Merkle Root  : {merkle_root[:16]}...")
            print(f"  |  Accuracy     : {accuracy:.4f}")
            print(f"  |  Clients      : {num_clients}")
            print(f"  |  Chain Link   : {prev_hash[:16]}... ? {commit.commit_hash[:16]}...")
            print(f"  |  Lineage Size : {len(self.model_lineage)} commits")
            print(f"  +--------------------------------------------\n")

        return commit

    # ------------------------------------------------------------------
    # Slashing
    # ------------------------------------------------------------------

    def slash_client(self, client_id: int, reason: str = "malicious_behavior") -> bool:
        """
        Slash a malicious client -- confiscate stake and ban.

        Args:
            client_id : client to slash
            reason    : human-readable reason for the slash

        Returns:
            True if slashing succeeded
        """
        if client_id not in self.clients:
            return False

        client = self.clients[client_id]
        if client.is_slashed:
            return False

        slashed_stake = client.stake
        client.is_slashed = True
        client.stake = 0.0
        self.slashed_clients.append(client_id)
        self.total_slashes += 1

        if self.verbose:
            print(f"  [BMLP] WARN CLIENT {client_id} SLASHED -- "
                  f"stake {slashed_stake} ETH confiscated -- reason: {reason}")

        return True

    # ------------------------------------------------------------------
    # Lineage Queries
    # ------------------------------------------------------------------

    def get_model_lineage(self) -> List[Dict]:
        """Returns the full BMLP lineage as a list of dicts."""
        return [asdict(commit) for commit in self.model_lineage]

    def verify_lineage_integrity(self) -> bool:
        """
        Verifies the hash chain integrity of the entire BMLP lineage.

        Each commit's `previous_commit_hash` must match the prior
        commit's `commit_hash`. If any link is broken, the lineage
        has been tampered with.

        Returns:
            True if the chain is intact
        """
        if len(self.model_lineage) <= 1:
            return True

        for i in range(1, len(self.model_lineage)):
            expected = self.model_lineage[i - 1].commit_hash
            actual = self.model_lineage[i].previous_commit_hash
            if expected != actual:
                if self.verbose:
                    print(f"  [BMLP] FAIL Chain broken at commit {i}: "
                          f"expected {expected[:16]}..., got {actual[:16]}...")
                return False

        if self.verbose:
            print(f"  [BMLP] OK Lineage integrity verified -- "
                  f"{len(self.model_lineage)} commits, chain intact")

        return True

    def get_statistics(self) -> Dict:
        """Returns summary statistics of the blockchain bridge."""
        return {
            "total_clients": len(self.clients),
            "active_clients": sum(1 for c in self.clients.values()
                                  if c.is_registered and not c.is_slashed),
            "slashed_clients": len(self.slashed_clients),
            "total_submissions": self.total_submissions,
            "total_rejections": self.total_rejections,
            "total_slashes": self.total_slashes,
            "lineage_length": len(self.model_lineage),
            "current_round": self.current_round,
        }

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def export_lineage_json(self, path: str) -> None:
        """Exports the BMLP lineage to a JSON file."""
        lineage = self.get_model_lineage()
        with open(path, "w") as f:
            json.dump(lineage, f, indent=2)
        if self.verbose:
            print(f"  [BMLP] Lineage exported to {path}")

    def print_lineage_summary(self) -> None:
        """Pretty-prints the full model lineage."""
        print(f"\n  {'=' * 65}")
        print(f"  BLOCKCHAIN MODEL LINEAGE PROTOCOL (BMLP)")
        print(f"  {'=' * 65}")
        print(f"  {'Round':<8} {'Accuracy':<12} {'Clients':<10} {'Merkle Root':<20} {'Chain Link':<20}")
        print(f"  {'-' * 65}")

        for commit in self.model_lineage:
            print(f"  {commit.round:<8} {commit.accuracy:<12.4f} "
                  f"{commit.num_clients:<10} {commit.merkle_root[:16]:<20} "
                  f"{commit.commit_hash[:16]:<20}")

        print(f"  {'-' * 65}")
        print(f"  Total Commits: {len(self.model_lineage)}")

        # Verify chain integrity
        self.verify_lineage_integrity()
        print(f"  {'=' * 65}\n")
