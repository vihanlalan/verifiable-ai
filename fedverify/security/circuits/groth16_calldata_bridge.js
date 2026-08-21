// fedverify/security/circuits/groth16_calldata_bridge.js
//
// Converts a snarkjs Groth16 proof + public signals into the exact
// calldata tuple format the exported Solidity verifier expects
// (uint[2] pA, uint[2][2] pB, uint[2] pC, uint[N] pubSignals).
//
// G2 points (pB) need their coordinate pairs reordered between snarkjs's
// internal representation and Solidity's expected order -- a well-known
// footgun if hand-rolled. snarkjs.groth16.exportSolidityCallData does this
// correctly, so we call it directly instead of re-deriving the swap.
//
// Usage: node groth16_calldata_bridge.js proof.json public.json
// Output (stdout): JSON array [pA, pB, pC, pubSignals], ready to
// json.loads() in Python and pass straight to a web3.py contract call.

const fs = require("fs");
const snarkjs = require("snarkjs");

async function main() {
    const proof = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
    const publicSignals = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

    const calldata = await snarkjs.groth16.exportSolidityCallData(proof, publicSignals);
    // calldata is "[a0,a1],[[b00,b01],[b10,b11]],[c0,c1],[p0,p1,...]"
    const asJsonArray = "[" + calldata + "]";
    process.stdout.write(asJsonArray);
}

main().catch((err) => {
    process.stderr.write(String(err && err.stack ? err.stack : err));
    process.exit(1);
});
