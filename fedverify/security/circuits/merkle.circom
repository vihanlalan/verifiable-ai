// fedverify/security/circuits/merkle.circom
//
// Standard binary Merkle inclusion proof over Poseidon(2). Proves that
// `leaf` is present at the position encoded by `pathIndices` in the tree
// whose root is `root`, given the sibling hashes `pathElements`.
//
// pathIndices[i] = 0  => current node is the LEFT child at level i
// pathIndices[i] = 1  => current node is the RIGHT child at level i
pragma circom 2.0.0;

include "../../../node_modules/circomlib/circuits/poseidon.circom";

template MerkleProof(depth) {
    signal input leaf;
    signal input pathElements[depth];
    signal input pathIndices[depth];
    signal output root;

    signal cur[depth + 1];
    cur[0] <== leaf;

    signal left[depth];
    signal right[depth];
    component hashers[depth];

    for (var i = 0; i < depth; i++) {
        // bit-ness constraint on the index
        pathIndices[i] * (pathIndices[i] - 1) === 0;

        // left = index ? pathElements[i] : cur[i]
        left[i]  <== cur[i] + pathIndices[i] * (pathElements[i] - cur[i]);
        // right = index ? cur[i] : pathElements[i]
        right[i] <== pathElements[i] + pathIndices[i] * (cur[i] - pathElements[i]);

        hashers[i] = Poseidon(2);
        hashers[i].inputs[0] <== left[i];
        hashers[i].inputs[1] <== right[i];
        cur[i + 1] <== hashers[i].out;
    }

    root <== cur[depth];
}
