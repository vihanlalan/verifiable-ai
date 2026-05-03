// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title  FedVerifyJudge
 * @author FedVerify Security Framework
 * @notice Autonomous on-chain judge for decentralized federated learning.
 *
 * This contract acts as the final gatekeeper in the FedVerify pipeline:
 *   1. Verifies ZK-Proof hashes submitted by FL clients
 *   2. Enforces spectral anomaly thresholds
 *   3. Slashes malicious clients (removes stake, bans participation)
 *   4. Records aggregated model hashes to the Blockchain Model Lineage
 *      Protocol (BMLP) — an immutable on-chain version history
 *
 * Trust model:
 *   - The `aggregator` role is the only address that can commit models
 *     and slash clients. In production, this would be a DAO or multisig.
 *   - Clients must register and stake ETH before participating.
 *   - Proofs are verified against a Merkle root committed by the aggregator.
 *
 * Architecture note:
 *   The actual ZK proof verification happens off-chain (in Python).
 *   This contract stores and enforces the *results* of that verification.
 *   A full on-chain verifier (e.g., Groth16) could replace the Merkle
 *   proof check in a production deployment.
 */
contract FedVerifyJudge {

    // ──────────────────────────────────────────────
    // State Variables
    // ──────────────────────────────────────────────

    /// @notice Address authorized to commit models and manage the protocol
    address public aggregator;

    /// @notice Spectral anomaly threshold (scaled by 1e18 for fixed-point)
    uint256 public spectralThreshold;

    /// @notice Minimum stake required to participate as a client
    uint256 public minimumStake;

    /// @notice Merkle root of the current round's valid ZK proofs
    bytes32 public currentProofMerkleRoot;

    /// @notice Current federated learning round number
    uint256 public currentRound;

    // ──────────────────────────────────────────────
    // Client Registry
    // ──────────────────────────────────────────────

    struct ClientInfo {
        bool     isRegistered;
        bool     isSlashed;
        uint256  stake;
        uint256  roundsParticipated;
        uint256  roundsRejected;
    }

    /// @notice Maps client addresses to their registration info
    mapping(address => ClientInfo) public clients;

    /// @notice List of all registered client addresses
    address[] public clientList;

    // ──────────────────────────────────────────────
    // Blockchain Model Lineage Protocol (BMLP)
    // ──────────────────────────────────────────────

    struct ModelCommit {
        bytes32 merkleRoot;       // Merkle root of aggregated model weights
        uint256 round;            // Federated learning round number
        uint256 accuracy;         // Model accuracy (scaled by 1e18)
        uint256 timestamp;        // Block timestamp
        uint256 blockNumber;      // Block number
        uint256 numClients;       // Number of honest clients in this round
        bytes32 proofMerkleRoot;  // Merkle root of accepted ZK proofs
    }

    /// @notice Immutable model lineage — append-only history
    ModelCommit[] public modelLineage;

    // ──────────────────────────────────────────────
    // Update Submissions
    // ──────────────────────────────────────────────

    struct UpdateSubmission {
        address client;
        bytes32 proofHash;
        uint256 spectralScore;    // Scaled by 1e18
        bytes32 weightHash;
        bool    accepted;
        uint256 round;
    }

    /// @notice Maps round -> client -> submission
    mapping(uint256 => mapping(address => UpdateSubmission)) public submissions;

    // ──────────────────────────────────────────────
    // Events
    // ──────────────────────────────────────────────

    event ClientRegistered(address indexed client, uint256 stake);
    event UpdateSubmitted(
        address indexed client,
        uint256 indexed round,
        bytes32 proofHash,
        uint256 spectralScore,
        bool    accepted
    );
    event ProofRejected(
        address indexed client,
        uint256 indexed round,
        string  reason
    );
    event ClientSlashed(
        address indexed client,
        uint256 slashedStake,
        string  reason
    );
    event ModelCommitted(
        uint256 indexed round,
        bytes32 merkleRoot,
        uint256 accuracy,
        uint256 numClients
    );
    event ThresholdUpdated(uint256 oldThreshold, uint256 newThreshold);
    event ProofMerkleRootUpdated(uint256 indexed round, bytes32 merkleRoot);

    // ──────────────────────────────────────────────
    // Modifiers
    // ──────────────────────────────────────────────

    modifier onlyAggregator() {
        require(msg.sender == aggregator, "FedVerify: caller is not aggregator");
        _;
    }

    modifier onlyRegistered() {
        require(clients[msg.sender].isRegistered, "FedVerify: client not registered");
        require(!clients[msg.sender].isSlashed, "FedVerify: client is slashed");
        _;
    }

    // ──────────────────────────────────────────────
    // Constructor
    // ──────────────────────────────────────────────

    /**
     * @notice Deploys the FedVerify Judge contract
     * @param _spectralThreshold Initial spectral anomaly threshold (scaled 1e18)
     * @param _minimumStake      Minimum ETH stake required for client registration
     */
    constructor(uint256 _spectralThreshold, uint256 _minimumStake) {
        aggregator        = msg.sender;
        spectralThreshold = _spectralThreshold;
        minimumStake      = _minimumStake;
        currentRound      = 0;
    }

    // ──────────────────────────────────────────────
    // Client Management
    // ──────────────────────────────────────────────

    /**
     * @notice Register as a federated learning client
     * @dev    Client must send at least `minimumStake` ETH
     */
    function registerClient() external payable {
        require(!clients[msg.sender].isRegistered, "FedVerify: already registered");
        require(msg.value >= minimumStake, "FedVerify: insufficient stake");

        clients[msg.sender] = ClientInfo({
            isRegistered:       true,
            isSlashed:          false,
            stake:              msg.value,
            roundsParticipated: 0,
            roundsRejected:     0
        });

        clientList.push(msg.sender);
        emit ClientRegistered(msg.sender, msg.value);
    }

    // ──────────────────────────────────────────────
    // Update Submission & Verification
    // ──────────────────────────────────────────────

    /**
     * @notice Submit a weight update with ZK proof and spectral score
     * @param proofHash     SHA-256 hash of the client's ZK proof
     * @param spectralScore Client's spectral anomaly score (scaled 1e18)
     * @param weightHash    Hash of the submitted weight update
     * @param merkleProof   Merkle proof path for ZK proof verification
     */
    function submitUpdate(
        bytes32   proofHash,
        uint256   spectralScore,
        bytes32   weightHash,
        bytes32[] calldata merkleProof
    ) external onlyRegistered {
        // 1. Verify ZK proof against Merkle root
        require(
            verifyProof(proofHash, merkleProof),
            "FedVerify: invalid ZK proof"
        );

        // 2. Enforce spectral threshold
        bool accepted = spectralScore <= spectralThreshold;

        // 3. Record submission
        submissions[currentRound][msg.sender] = UpdateSubmission({
            client:        msg.sender,
            proofHash:     proofHash,
            spectralScore: spectralScore,
            weightHash:    weightHash,
            accepted:      accepted,
            round:         currentRound
        });

        clients[msg.sender].roundsParticipated++;

        if (!accepted) {
            clients[msg.sender].roundsRejected++;
            emit ProofRejected(msg.sender, currentRound, "spectral_threshold_exceeded");
        }

        emit UpdateSubmitted(msg.sender, currentRound, proofHash, spectralScore, accepted);
    }

    /**
     * @notice Verify a ZK proof hash against the current Merkle root
     * @param proofHash   The hash to verify
     * @param merkleProof The Merkle proof path
     * @return True if the proof is valid
     */
    function verifyProof(
        bytes32   proofHash,
        bytes32[] calldata merkleProof
    ) public view returns (bool) {
        if (currentProofMerkleRoot == bytes32(0)) {
            // No Merkle root set yet — accept all proofs (bootstrap phase)
            return true;
        }

        bytes32 computedHash = proofHash;
        for (uint256 i = 0; i < merkleProof.length; i++) {
            bytes32 proofElement = merkleProof[i];
            if (computedHash <= proofElement) {
                computedHash = keccak256(abi.encodePacked(computedHash, proofElement));
            } else {
                computedHash = keccak256(abi.encodePacked(proofElement, computedHash));
            }
        }

        return computedHash == currentProofMerkleRoot;
    }

    // ──────────────────────────────────────────────
    // BMLP — Blockchain Model Lineage Protocol
    // ──────────────────────────────────────────────

    /**
     * @notice Commit a new aggregated model to the immutable lineage
     * @dev    Only callable by the aggregator after a successful round
     * @param merkleRoot  Merkle root of the aggregated global model weights
     * @param accuracy    Model accuracy on the test set (scaled 1e18)
     * @param numClients  Number of honest clients in this round
     */
    function commitModel(
        bytes32 merkleRoot,
        uint256 accuracy,
        uint256 numClients
    ) external onlyAggregator {
        require(merkleRoot != bytes32(0), "FedVerify: empty merkle root");

        currentRound++;

        ModelCommit memory commit = ModelCommit({
            merkleRoot:      merkleRoot,
            round:           currentRound,
            accuracy:        accuracy,
            timestamp:       block.timestamp,
            blockNumber:     block.number,
            numClients:      numClients,
            proofMerkleRoot: currentProofMerkleRoot
        });

        modelLineage.push(commit);
        emit ModelCommitted(currentRound, merkleRoot, accuracy, numClients);
    }

    // ──────────────────────────────────────────────
    // Slashing
    // ──────────────────────────────────────────────

    /**
     * @notice Slash a malicious client — confiscate stake and ban
     * @param client Address of the client to slash
     * @param reason Human-readable reason for slashing
     */
    function slashClient(
        address client,
        string calldata reason
    ) external onlyAggregator {
        require(clients[client].isRegistered, "FedVerify: client not registered");
        require(!clients[client].isSlashed, "FedVerify: already slashed");

        uint256 slashedAmount = clients[client].stake;
        clients[client].isSlashed = true;
        clients[client].stake = 0;

        // Transfer slashed stake to aggregator (in production: burn or DAO treasury)
        payable(aggregator).transfer(slashedAmount);

        emit ClientSlashed(client, slashedAmount, reason);
    }

    // ──────────────────────────────────────────────
    // Admin Functions
    // ──────────────────────────────────────────────

    /**
     * @notice Update the spectral anomaly threshold
     * @param newThreshold New threshold value (scaled 1e18)
     */
    function setSpectralThreshold(uint256 newThreshold) external onlyAggregator {
        uint256 old = spectralThreshold;
        spectralThreshold = newThreshold;
        emit ThresholdUpdated(old, newThreshold);
    }

    /**
     * @notice Set the Merkle root of valid ZK proofs for the current round
     * @param merkleRoot The computed Merkle root
     */
    function setProofMerkleRoot(bytes32 merkleRoot) external onlyAggregator {
        currentProofMerkleRoot = merkleRoot;
        emit ProofMerkleRootUpdated(currentRound, merkleRoot);
    }

    // ──────────────────────────────────────────────
    // View Functions
    // ──────────────────────────────────────────────

    /**
     * @notice Get the total number of model commits in the lineage
     * @return Length of the modelLineage array
     */
    function getModelHistoryLength() external view returns (uint256) {
        return modelLineage.length;
    }

    /**
     * @notice Get the number of registered clients
     * @return Length of the clientList array
     */
    function getClientCount() external view returns (uint256) {
        return clientList.length;
    }

    /**
     * @notice Check if a client is in good standing
     * @param client Address to check
     * @return True if registered and not slashed
     */
    function isClientActive(address client) external view returns (bool) {
        return clients[client].isRegistered && !clients[client].isSlashed;
    }
}
