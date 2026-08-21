"""
fedverify/security/circuit_params.py

Shared constants between the Python prover/verifier and the circom circuit
(fedverify/security/circuits/main.circom). Any change here MUST be mirrored
in main.circom's `GradientStep(...)` instantiation, or witnesses generated
by Python will not satisfy the compiled circuit.
"""

# Network shape proved by the circuit: IN -> HID (ReLU) -> OUT, batch BATCH.
IN = 8
HID = 4
OUT = 2
BATCH = 4
DEPTH = 2  # log2(BATCH), Merkle tree depth over the batch

# Fixed-point scale: real value v is represented as round(v * SCALE).
FRAC_BITS = 16
SCALE = 1 << FRAC_BITS

# Range-check bit width used throughout the circuit's TruncDiv/IsNonNegative
# gadgets. Must stay comfortably above the largest raw accumulator magnitude
# (see fixed_point.circom header) and comfortably below the BN128 scalar
# field size (~2^254).
PK = 100

# BN128 (alt_bn128) scalar field prime -- the field circom/snarkjs compile
# against by default.
FIELD_PRIME = 21888242871839275222246405745257275088548364400416034343698204186575808495617
