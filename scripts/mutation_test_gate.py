#!/usr/bin/env python3
"""
mutation_test_gate.py -- Mutation test for the Dual-Layer Traceability
Protocol's B1/B2 gate-dominance verdict (traceability.py).

Proves the traceability tool has actual DETECTION power, not just a
self-consistent audit trail: it compiles the canonical contracts/Verifier.sol
(the honest baseline) and a MUTATED copy with the security-critical
`require(isVerifiedNode[msg.sender])` gate removed from updateGlobalModel,
runs the same B1/B2 audit against both, and asserts:

  - the honest contract's B1/B2 storage-slot check PASSES (shared state
    variable `isVerifiedNode` found), and the verdict is PASS
  - the mutant's storage-slot check FAILS (no shared state variable --
    the update function is no longer gated by anything the verification
    function sets), and the verdict is FAIL

This mutation test previously exposed a real bug in traceability.py:
`print_audit_table`'s VERDICT line only checked B1/B2 PC-range overlap,
never the storage-slot/shared-state result -- so a mutant with the
require() silently dropped still printed VERDICT: PASS, even though the
storage-slot check right above it correctly printed FAIL. Fixed in
traceability.py; this script guards against that regressing.

Requires: `npm install solc` at the repo root (for compile_to_combined.js).

Run from the project root:
    node scripts/compile_to_combined.js contracts/Verifier.sol /tmp/x.json  # sanity check solc is installed
    python scripts/mutation_test_gate.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from traceability import run_audit  # noqa: E402

REPO_ROOT = Path(__file__).parents[1]
CANONICAL_SOL = REPO_ROOT / "contracts" / "Verifier.sol"
COMPILE_SCRIPT = REPO_ROOT / "scripts" / "compile_to_combined.js"

VERIFY_FN = ["verifyGradient"]
UPDATE_FN = ["updateGlobalModel"]


def _compile(sol_path: Path, out_path: Path) -> dict:
    result = subprocess.run(
        ["node", str(COMPILE_SCRIPT), str(sol_path), str(out_path)],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    if result.returncode != 0:
        raise RuntimeError(f"solc compilation failed for {sol_path}:\n{result.stderr}")
    return json.loads(out_path.read_text())


def _make_mutant(tmp_dir: Path) -> Path:
    """Copies the canonical contract with the require() gate removed from
    updateGlobalModel."""
    source = CANONICAL_SOL.read_text()
    needle = 'require(isVerifiedNode[msg.sender], "node not verified: cannot update global model");'
    if needle not in source:
        raise RuntimeError(
            "mutation_test_gate.py's target require() string wasn't found in "
            f"{CANONICAL_SOL} -- the contract source has likely changed; "
            "update the `needle` string in this script to match."
        )
    mutated = source.replace(needle, "// MUTATION: require() gate silently dropped")
    mutant_path = tmp_dir / "Verifier_mutant.sol"
    mutant_path.write_text(mutated)
    return mutant_path


def _check(sol_path: Path, contract_name: str, tmp_dir: Path, label: str):
    combined_path = tmp_dir / f"{sol_path.stem}_combined.json"
    _compile(sol_path, combined_path)

    contract_key = f"{sol_path.name}:{contract_name}"
    results, shared_state = run_audit(
        str(combined_path), contract_key, VERIFY_FN, UPDATE_FN, use_runtime=True,
    )

    b1_pcs = set()
    b2_pcs = set()
    for r in results:
        if r.label.startswith("B1"):
            b1_pcs |= r.pc_set
        elif r.label.startswith("B2"):
            b2_pcs |= r.pc_set
    overlap = b1_pcs & b2_pcs

    print(f"  [{label}] B1 PCs={len(b1_pcs)} B2 PCs={len(b2_pcs)} "
          f"overlap={len(overlap)} shared_state={bool(shared_state)}")

    return bool(b1_pcs) and not overlap and bool(shared_state)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        print("Compiling and auditing the HONEST canonical contract...")
        honest_pass = _check(CANONICAL_SOL, "Verifier", tmp_dir, "honest")

        print("Compiling and auditing the MUTATED contract (require() dropped)...")
        mutant_path = _make_mutant(tmp_dir)
        mutant_pass = _check(mutant_path, "Verifier", tmp_dir, "mutant")

    print()
    ok = True
    if honest_pass:
        print("PASS: honest contract's gate-dominance audit correctly PASSES")
    else:
        print("FAIL: honest contract's gate-dominance audit did NOT pass -- unexpected!")
        ok = False

    if not mutant_pass:
        print("PASS: mutant's gate-dominance audit correctly FAILS (gate removal detected)")
    else:
        print("FAIL: mutant's gate-dominance audit did NOT fail -- the traceability "
              "tool failed to detect a removed security gate!")
        ok = False

    print()
    if ok:
        print("MUTATION TEST PASSED -- the traceability tool has real detection power.")
    else:
        print("MUTATION TEST FAILED -- see above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
