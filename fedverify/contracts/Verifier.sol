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
 *   submitUpdate() verifies proofs via an off-chain-computed Merkle root
 *   (the aggregator commits currentProofMerkleRoot after checking proofs
 *   off-chain). submitUpdateWithSnarkProof() is the fully on-chain
 *   alternative: it calls a deployed Groth16Verifier contract directly,
 *   so proof validity is enforced by an EVM pairing-check transaction,
 *   not trusted from an off-chain report. Both paths are kept side by
 *   side rather than merged, so existing Merkle-based deployments/tests
 *   are unaffected by the addition.
 */
interface IGroth16Verifier {
    function verifyProof(
        uint[2] calldata _pA,
        uint[2][2] calldata _pB,
        uint[2] calldata _pC,
        uint[4] calldata _pubSignals
    ) external view returns (bool);
}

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

    /// @notice Deployed Groth16 verifier for GradientStep proofs, used by
    ///         submitUpdateWithSnarkProof (the fully on-chain proof path)
    IGroth16Verifier public snarkVerifier;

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
     * @param _snarkVerifier     Deployed Groth16Verifier address for GradientStep
     *                           proofs (pass address(0) to disable
     *                           submitUpdateWithSnarkProof)
     */
    constructor(uint256 _spectralThreshold, uint256 _minimumStake, address _snarkVerifier) {
        aggregator        = msg.sender;
        spectralThreshold = _spectralThreshold;
        minimumStake      = _minimumStake;
        currentRound      = 0;
        snarkVerifier      = IGroth16Verifier(_snarkVerifier);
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

    /**
     * @notice Submit a weight update proved via a real on-chain Groth16
     *         proof (GradientStep circuit), instead of the off-chain
     *         Merkle-root path in submitUpdate().
     * @dev    require(snarkVerifier.verifyProof(...)) performs an actual
     *         EVM pairing-check transaction -- a forged (pA,pB,pC) cannot
     *         satisfy it, so this reverts before any state is written,
     *         same guarantee as submitUpdate() but enforced by the chain
     *         itself rather than trusted from an aggregator-reported root.
     * @param pA,pB,pC     Groth16 proof points (snarkjs calldata format)
     * @param pubSignals   The circuit's public signals
     *                     [batchRoot, w0Commit, w1Commit, lr]
     * @param spectralScore Client's spectral anomaly score (scaled 1e18)
     * @param weightHash    Hash of the submitted weight update
     */
    function submitUpdateWithSnarkProof(
        uint[2] calldata pA,
        uint[2][2] calldata pB,
        uint[2] calldata pC,
        uint[4] calldata pubSignals,
        uint256 spectralScore,
        bytes32 weightHash
    ) external onlyRegistered {
        require(
            snarkVerifier.verifyProof(pA, pB, pC, pubSignals),
            "FedVerify: invalid SNARK proof"
        );

        bytes32 proofHash = keccak256(abi.encodePacked(pA, pB, pC, pubSignals));
        bool accepted = spectralScore <= spectralThreshold;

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

    // ──────────────────────────────────────────────
    // Parameter-Granular Merkle Verification (BMLP extension)
    // ──────────────────────────────────────────────

    /**
     * @notice Verifies that `leaf` is the committed value of a SINGLE
     *         weight at `index` within a layer whose root was committed
     *         via `layerRoot`, using an ordered (positional) Merkle proof.
     * @dev    The full per-parameter tree only ever exists off-chain
     *         (fedverify/contracts/parameter_merkle.py); this is the
     *         verification half of getParameterProof(layer, index) -- a
     *         Merkle root can't be un-hashed on demand to hand back a
     *         proof, so extraction stays off-chain and only the check
     *         that a claimed (index, leaf) pair is consistent with a
     *         previously committed root happens on-chain.
     *         Unlike verifyProof()'s sorted-pair hashing (which only
     *         proves one-of-N set membership), this walks the proof using
     *         `index`'s bits to fix left/right ordering at each level, so
     *         it proves membership AT a specific position.
     * @param layerRoot Root previously committed for this layer
     * @param index     Position of the leaf within the (padded,
     *                   power-of-two) layer this root was built over
     * @param leaf      keccak256(uint256(index) || fixedPointValue),
     *                   matching parameter_merkle.py's `_leaf`
     * @param proof     Sibling hashes from leaf level up to the root
     */
    function verifyParameterProof(
        bytes32 layerRoot,
        uint256 index,
        bytes32 leaf,
        bytes32[] calldata proof
    ) public pure returns (bool) {
        bytes32 node = leaf;
        uint256 idx = index;
        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 sibling = proof[i];
            if (idx & 1 == 1) {
                node = keccak256(abi.encodePacked(sibling, node));
            } else {
                node = keccak256(abi.encodePacked(node, sibling));
            }
            idx >>= 1;
        }
        return node == layerRoot;
    }
}
