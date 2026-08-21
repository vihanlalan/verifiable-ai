// fedverify/security/circuits/commit.circom
//
// Poseidon-based commitment to an array of field elements of arbitrary
// length. Poseidon(nInputs) in circomlib only supports up to 16 inputs per
// call, so longer arrays (e.g. a flattened weight tensor) are committed via
// sequential chaining:
//
//   acc_0 = 0
//   acc_i = Poseidon(acc_{i-1}, in[i])
//   commitment = acc_n
//
// This is the same chaining scheme used on the Python side (see
// fedverify/security/poseidon_commit.py) so both sides compute identical
// commitments.
pragma circom 2.0.0;

include "../../../node_modules/circomlib/circuits/poseidon.circom";

template CommitArray(n) {
    signal input in[n];
    signal output out;

    signal acc[n + 1];
    acc[0] <== 0;

    component hashers[n];
    for (var i = 0; i < n; i++) {
        hashers[i] = Poseidon(2);
        hashers[i].inputs[0] <== acc[i];
        hashers[i].inputs[1] <== in[i];
        acc[i + 1] <== hashers[i].out;
    }

    out <== acc[n];
}
