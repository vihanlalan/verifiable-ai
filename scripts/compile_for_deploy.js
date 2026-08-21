// scripts/compile_for_deploy.js
//
// Compiles a Solidity file and writes {abi, bytecode} JSON per contract,
// for deployment via web3.py (fedverify/contracts/onchain_demo.py).
// Separate from compile_to_combined.js, which targets traceability.py's
// combined-json schema (AST + srcmap) rather than deployment artifacts.
const fs = require("fs");
const path = require("path");
const solc = require("solc");

const contractPath = process.argv[2];
const outPath = process.argv[3];
const source = fs.readFileSync(contractPath, "utf8");
const fileName = path.basename(contractPath);

const input = {
  language: "Solidity",
  sources: { [fileName]: { content: source } },
  settings: {
    optimizer: { enabled: true, runs: 200 },
    outputSelection: {
      "*": { "*": ["abi", "evm.bytecode.object"] },
    },
  },
};

const output = JSON.parse(solc.compile(JSON.stringify(input)));

if (output.errors) {
  const fatal = output.errors.filter(e => e.severity === "error");
  for (const e of output.errors) console.error(e.formattedMessage);
  if (fatal.length) process.exit(1);
}

const result = {};
for (const contractName of Object.keys(output.contracts[fileName])) {
  const c = output.contracts[fileName][contractName];
  result[contractName] = {
    abi: c.abi,
    bytecode: "0x" + c.evm.bytecode.object,
  };
}

fs.writeFileSync(outPath, JSON.stringify(result, null, 2));
console.log(`Compiled with solc ${solc.version()}`);
console.log(`Wrote ${outPath}`);
console.log(`Contracts: ${Object.keys(result).join(", ")}`);
