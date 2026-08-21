// fedverify/security/circuits/main.circom
//
// Concrete instantiation of GradientStep for FedVerify's Phase A prototype:
//   8 input features -> 4 ReLU hidden units -> 2 outputs, batch size 4
//   (Merkle depth 2), Q16 fixed point, PK=100 range-check width.
//
// These parameters must exactly match fedverify/security/circuit_params.py
// on the Python side.
pragma circom 2.0.0;

include "gradient_step.circom";

component main {public [batchRoot, w0Commit, w1Commit, lr]} =
    GradientStep(8, 4, 2, 4, 2, 16, 100);
