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
 *   5. Proof of Sampling: a client may commit to its update's Groth16
 *      public statement WITHOUT a proof; a random draw (from a block hash
 *      unknown at submission time) selects a fraction of those commitments
 *      for audit, and an audited client must post the real proof before a
 *      deadline or lose its whole stake (see submitUpdateSampled).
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
        auditProbabilityBps = 2000;  // 20% of sampled submissions are audited
        auditWindowBlocks   = 20;    // blocks an audited client has to answer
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
    // Proof of Sampling — random Groth16 audits
    // ──────────────────────────────────────────────
    //
    // Proving every update with Groth16 is too slow (~23 s per proof), so
    // instead a client commits to the proof's PUBLIC STATEMENT
    // [batchRoot, w0Commit, w1Commit, lr] and only has to back it with a
    // real proof if it is randomly selected for audit:
    //
    //   1. submitUpdateSampled()  -- client commits at block n.
    //   2. drawAudit()            -- anyone, once block n+1 exists. The
    //      seed is keccak(blockhash(n+1), client, round), which did not
    //      exist when the client committed, so it cannot pick a statement
    //      knowing whether it will be checked. Selected w.p.
    //      auditProbabilityBps / 10000.
    //   3. respondToAudit()       -- the audited client posts (pA,pB,pC) plus the 4
    //      signals, which must hash to the committed statementHash;
    //      the contract verifies it on-chain against the STORED statement.
    //   4. slashUnansweredAudit() -- anyone, after the deadline: an audit
    //      that was not answered with a valid proof forfeits the stake.
    //
    // A cheater who commits to a statement it cannot prove is caught with
    // probability p per round, so cheating is irrational whenever
    // p * stake > gain from one cheated round.
    //
    // Binding: a statement must start from roundModelCommit[round] (w0)
    // and can be committed only once ever, so a cheater cannot recycle a
    // statement it can already prove. The link from w1Commit to the
    // weights actually sent for aggregation is NOT checked here (the chain
    // never sees the weights): the aggregator must recompute the Poseidon
    // commitment of the received weights and drop a mismatch off-chain.
    //
    // Randomness caveat: a block hash can be biased by the block's
    // producer (it may withhold a block). Production deployments should
    // use a VRF (e.g. Chainlink VRF) or RANDAO with a delay instead.

    /// @notice Audit probability in basis points (10000 = every submission)
    uint256 public auditProbabilityBps;

    /// @notice Blocks an audited client has to post its proof
    uint256 public auditWindowBlocks;

    /// @dev Two storage slots: the statement is kept as its hash (the
    ///      client re-sends the 4 signals with its proof), and the block
    ///      numbers and flags are packed together.
    struct SampledCommitment {
        bytes32 statementHash;    // keccak([batchRoot, w0Commit, w1Commit, lr])
        uint64  submitBlock;
        uint64  deadlineBlock;
        bool    drawn;
        bool    selected;
        bool    resolved;         // not selected, proof posted, or slashed
    }

    /// @dev round -> client -> commitment (read via getSampledCommitment)
    mapping(uint256 => mapping(address => SampledCommitment)) internal sampled;

    /// @notice Poseidon commitment (w0Commit) to the global model every
    ///         sampled statement of a round must start from. Set by the
    ///         aggregator; zero means sampled submissions are closed.
    mapping(uint256 => uint256) public roundModelCommit;

    /// @notice keccak(pubSignals) of every statement ever committed. A
    ///         statement can be used once: otherwise a cheater could
    ///         re-commit a statement it (or anyone) already proved and
    ///         always survive the audit.
    mapping(bytes32 => bool) public usedStatements;

    event SampledUpdateCommitted(address indexed client, uint256 indexed round, uint256 randomnessBlock);
    event AuditDrawn(address indexed client, uint256 indexed round, bool selected, bytes32 seed);
    event AuditPassed(address indexed client, uint256 indexed round);
    event AuditParamsUpdated(uint256 probabilityBps, uint256 windowBlocks);
    event RoundModelCommitSet(uint256 indexed round, uint256 w0Commit);

    /**
     * @notice Commit to an update's Groth16 public statement without a proof
     * @param pubSignals    [batchRoot, w0Commit, w1Commit, lr] the client
     *                      must be able to prove if audited
     * @param spectralScore Client's spectral anomaly score (scaled 1e18)
     * @param weightHash    Hash of the submitted weight update
     */
    function submitUpdateSampled(
        uint256[4] calldata pubSignals,
        uint256 spectralScore,
        bytes32 weightHash
    ) external onlyRegistered {
        SampledCommitment storage c = sampled[currentRound][msg.sender];
        require(c.submitBlock == 0, "FedVerify: already committed this round");
        require(
            submissions[currentRound][msg.sender].client == address(0),
            "FedVerify: already submitted this round"
        );

        uint256 w0 = roundModelCommit[currentRound];
        require(w0 != 0, "FedVerify: round model commit not set");
        require(pubSignals[1] == w0, "FedVerify: statement not from current model");

        bytes32 statementHash = keccak256(abi.encodePacked(pubSignals));
        require(!usedStatements[statementHash], "FedVerify: statement already used");
        usedStatements[statementHash] = true;

        c.statementHash = statementHash;
        c.submitBlock   = uint64(block.number);

        bool accepted = spectralScore <= spectralThreshold;

        submissions[currentRound][msg.sender] = UpdateSubmission({
            client:        msg.sender,
            proofHash:     statementHash,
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

        emit UpdateSubmitted(msg.sender, currentRound, statementHash, spectralScore, accepted);
        emit SampledUpdateCommitted(msg.sender, currentRound, block.number + 1);
    }

    /**
     * @notice Draw whether a sampled commitment is audited. Callable by
     *         anyone once the randomness block (submitBlock + 1) is mined.
     * @dev    If nobody draws within 256 blocks, blockhash() returns 0 and
     *         the commitment is audited by default -- so delaying the draw
     *         can never help a cheater escape.
     */
    function drawAudit(uint256 round, address client) external {
        SampledCommitment storage c = sampled[round][client];
        require(c.submitBlock != 0, "FedVerify: no sampled commitment");
        require(!c.drawn, "FedVerify: audit already drawn");

        uint256 randomnessBlock = c.submitBlock + 1;
        require(block.number > randomnessBlock, "FedVerify: randomness block not mined yet");

        bytes32 blockHash = blockhash(randomnessBlock);
        bytes32 seed;
        bool selected;
        if (blockHash == bytes32(0)) {
            selected = true;  // fail-safe: stale draw means audit
        } else {
            seed = keccak256(abi.encodePacked(blockHash, client, round));
            selected = uint256(seed) % 10000 < auditProbabilityBps;
        }

        c.drawn    = true;
        c.selected = selected;
        if (selected) {
            c.deadlineBlock = uint64(block.number + auditWindowBlocks);
        } else {
            c.resolved = true;
        }
        emit AuditDrawn(client, round, selected, seed);
    }

    /**
     * @notice Answer an open audit with a real Groth16 proof of the
     *         statement committed in submitUpdateSampled()
     * @param pubSignals The committed statement; must hash to the stored one
     */
    function respondToAudit(
        uint256 round,
        uint[2] calldata pA,
        uint[2][2] calldata pB,
        uint[2] calldata pC,
        uint[4] calldata pubSignals
    ) external {
        SampledCommitment storage c = sampled[round][msg.sender];
        require(c.selected && !c.resolved, "FedVerify: no open audit");
        require(block.number <= c.deadlineBlock, "FedVerify: audit deadline passed");
        require(
            keccak256(abi.encodePacked(pubSignals)) == c.statementHash,
            "FedVerify: not the committed statement"
        );
        require(
            snarkVerifier.verifyProof(pA, pB, pC, pubSignals),
            "FedVerify: invalid SNARK proof"
        );

        c.resolved = true;
        emit AuditPassed(msg.sender, round);
    }

    /**
     * @notice Slash a client whose audit deadline passed without a valid
     *         proof. Callable by anyone; the stake goes to the aggregator,
     *         same as slashClient().
     */
    function slashUnansweredAudit(uint256 round, address client) external {
        SampledCommitment storage c = sampled[round][client];
        require(c.selected && !c.resolved, "FedVerify: no open audit");
        require(block.number > c.deadlineBlock, "FedVerify: audit deadline not reached");

        c.resolved = true;

        ClientInfo storage info = clients[client];
        if (!info.isSlashed) {
            uint256 amount = info.stake;
            info.isSlashed = true;
            info.stake = 0;
            payable(aggregator).transfer(amount);
            emit ClientSlashed(client, amount, "failed_random_audit");
        }
    }

    /// @notice Read a sampled commitment
    function getSampledCommitment(uint256 round, address client)
        external
        view
        returns (
            bytes32 statementHash,
            uint256 submitBlock,
            bool drawn,
            bool selected,
            bool resolved,
            uint256 deadlineBlock
        )
    {
        SampledCommitment storage c = sampled[round][client];
        return (c.statementHash, c.submitBlock, c.drawn, c.selected, c.resolved, c.deadlineBlock);
    }

    /// @notice Tune the audit probability (basis points) and answer window
    function setAuditParams(uint256 probabilityBps, uint256 windowBlocks) external onlyAggregator {
        require(probabilityBps <= 10000, "FedVerify: probability above 100%");
        require(windowBlocks > 0, "FedVerify: empty audit window");
        auditProbabilityBps = probabilityBps;
        auditWindowBlocks   = windowBlocks;
        emit AuditParamsUpdated(probabilityBps, windowBlocks);
    }

    /// @notice Publish the round's global-model commitment (the circuit's
    ///         w0Commit for the model clients start this round from)
    function setRoundModelCommit(uint256 w0Commit) external onlyAggregator {
        require(w0Commit != 0, "FedVerify: empty model commit");
        roundModelCommit[currentRound] = w0Commit;
        emit RoundModelCommitSet(currentRound, w0Commit);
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
