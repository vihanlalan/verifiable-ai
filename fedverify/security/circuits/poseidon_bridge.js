// fedverify/security/circuits/poseidon_bridge.js
//
// Node-side Poseidon helper, invoked as a subprocess from Python
// (fedverify/security/poseidon_commit.py). Uses circomlibjs's poseidon,
// which is the exact same permutation/round-constants family the
// circomlib .circom templates compile against, so results match the
// in-circuit CommitArray / MerkleProof computations bit-for-bit.
//
// Commands (all read one JSON object from stdin, write one JSON object
// to stdout):
//
//   commit      { "values": ["<dec>", ...] }
//               -> { "commitment": "<dec>" }
//               Sequential chain: acc0=0, acc_i = Poseidon(acc_{i-1}, v_i)
//               -- matches commit.circom's CommitArray template.
//
//   merkle      { "leaves": ["<dec>", ...] }   (length must be a power of 2)
//               -> { "root": "<dec>",
//                    "proofs": [ { "pathElements": ["<dec>",...],
//                                  "pathIndices": [0/1,...] }, ... ] }
//               -- matches merkle.circom's MerkleProof template.

const circomlibjs = require("circomlibjs");

function readStdin() {
    return new Promise((resolve, reject) => {
        let data = "";
        process.stdin.on("data", (chunk) => (data += chunk));
        process.stdin.on("end", () => resolve(data));
        process.stdin.on("error", reject);
    });
}

async function main() {
    const command = process.argv[2];
    const raw = await readStdin();
    const req = JSON.parse(raw);

    const poseidon = await circomlibjs.buildPoseidon();
    const F = poseidon.F;

    const hash2 = (a, b) => F.toObject(poseidon([BigInt(a), BigInt(b)])).toString();

    if (command === "commit") {
        let acc = "0";
        for (const v of req.values) {
            acc = hash2(acc, v);
        }
        process.stdout.write(JSON.stringify({ commitment: acc }));
        return;
    }

    if (command === "merkle") {
        const leaves = req.leaves.slice();
        const n = leaves.length;
        if (n === 0 || (n & (n - 1)) !== 0) {
            throw new Error("merkle: number of leaves must be a power of 2, got " + n);
        }
        const depth = Math.log2(n);

        // Build all tree levels bottom-up.
        const levels = [leaves];
        for (let d = 0; d < depth; d++) {
            const cur = levels[d];
            const next = [];
            for (let i = 0; i < cur.length; i += 2) {
                next.push(hash2(cur[i], cur[i + 1]));
            }
            levels.push(next);
        }
        const root = levels[depth][0];

        const proofs = [];
        for (let leafIdx = 0; leafIdx < n; leafIdx++) {
            const pathElements = [];
            const pathIndices = [];
            let idx = leafIdx;
            for (let d = 0; d < depth; d++) {
                const level = levels[d];
                const isRight = idx % 2 === 1;
                const siblingIdx = isRight ? idx - 1 : idx + 1;
                pathElements.push(level[siblingIdx]);
                pathIndices.push(isRight ? 1 : 0);
                idx = Math.floor(idx / 2);
            }
            proofs.push({ pathElements, pathIndices });
        }

        process.stdout.write(JSON.stringify({ root, proofs }));
        return;
    }

    throw new Error("Unknown command: " + command);
}

main().catch((err) => {
    process.stderr.write(String(err && err.stack ? err.stack : err));
    process.exit(1);
});
