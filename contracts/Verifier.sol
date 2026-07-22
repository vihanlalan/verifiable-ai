// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Verifier — Autonomous Judge for FedVerify
/// @notice Enforces that only cryptographically verified gradient updates
///         (passed via off-chain ZKP + SVD checks) can update the global model.
contract Verifier {
    address public owner;
    bytes32 public globalModelHash;
    uint256 public round;

    mapping(address => bool) public isVerifiedNode;
    mapping(address => uint256) public strikes;

    event ModelUpdated(uint256 indexed round, bytes32 newModelHash, address indexed node);
    event NodeSlashed(address indexed node, uint256 strikes);

    constructor() {
        owner = msg.sender;
    }

    /// @notice Marks a node as verified after it passes the off-chain ZKP + SVD pipeline.
    /// @dev This is the B1 (verification) security boundary. If a compiler bug or
    ///      optimizer pass ever eliminates this require(), unverified nodes could
    ///      slip through to updateGlobalModel.
    function verifyGradient(address node, bool passedZKProof, bool passedSpectralFilter) external {
        require(msg.sender == owner, "only owner may attest verification");
        require(passedZKProof == true, "ZK proof of sampling failed");
        require(passedSpectralFilter == true, "SVD spectral filter rejected update");
        isVerifiedNode[node] = true;
    }

    /// @notice Slashes a node that failed verification (trust revocation).
    function slashNode(address node) external {
        require(msg.sender == owner, "only owner may slash");
        strikes[node] += 1;
        isVerifiedNode[node] = false;
        emit NodeSlashed(node, strikes[node]);
    }

    /// @notice B2 (state update) — mutates the canonical global model hash.
    /// @dev Gated by isVerifiedNode, which must ONLY ever be set inside verifyGradient.
    function updateGlobalModel(bytes32 newModelHash) external {
        require(isVerifiedNode[msg.sender], "node not verified: cannot update global model");
        globalModelHash = newModelHash;
        round += 1;
        emit ModelUpdated(round, newModelHash, msg.sender);
    }
}
