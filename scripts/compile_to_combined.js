const fs = require("fs");
const path = require("path");
const solc = require("solc");

const contractPath = process.argv[2];
const outPath = process.argv[3];
const optimize = process.argv.includes("--optimize");
const viaIR = process.argv.includes("--via-ir");
const source = fs.readFileSync(contractPath, "utf8");
const fileName = path.basename(contractPath);

// Optimizer is OFF by default -- the scope limitation we flagged: AST<->EVM
// traceability assumes a clean 1:1 mapping, which the optimizer's
// inlining/dead-code-elimination can break. Pass --optimize (optionally
// with --via-ir) to compile WITH optimization instead, so
// scripts/mutation_test_judge.py can prove the dominance analysis still
// holds under the exact conditions where a compiler-introduced bypass is
// most likely to actually occur.
const input = {
  language: "Solidity",
  sources: {
    [fileName]: { content: source },
  },
  settings: {
    optimizer: { enabled: optimize, runs: 200 },
    ...(viaIR ? { viaIR: true } : {}),
    outputSelection: {
      "*": {
        "*": ["evm.bytecode.object", "evm.deployedBytecode.object", "evm.deployedBytecode.sourceMap"],
        "": ["ast"],
      },
    },
  },
};

const output = JSON.parse(solc.compile(JSON.stringify(input)));

if (output.errors) {
  const fatal = output.errors.filter(e => e.severity === "error");
  for (const e of output.errors) console.error(e.formattedMessage);
  if (fatal.length) process.exit(1);
}

// --- Convert solc's standard-json output into the combined-json schema
// that traceability.py already expects, so the parser stays unmodified
// and validated the same way regardless of which solc invocation style
// produced the artifact.
const combined = { contracts: {}, sourceList: [fileName], sources: {} };

combined.sources[fileName] = { AST: output.sources[fileName].ast };

for (const contractName of Object.keys(output.contracts[fileName])) {
  const c = output.contracts[fileName][contractName];
  const key = `${fileName}:${contractName}`;
  combined.contracts[key] = {
    bin: c.evm.bytecode.object,
    "bin-runtime": c.evm.deployedBytecode.object,
    srcmap: "", // not requested; runtime srcmap is what traceability.py uses
    "srcmap-runtime": c.evm.deployedBytecode.sourceMap,
  };
}

fs.writeFileSync(outPath, JSON.stringify(combined, null, 2));
console.log(`Compiled with solc ${solc.version()}`);
console.log(`Wrote ${outPath}`);
console.log(`Contracts: ${Object.keys(combined.contracts).join(", ")}`);
