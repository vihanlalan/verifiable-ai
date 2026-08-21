#!/usr/bin/env python3
"""
mutation_test_judge.py -- Mutation tests for audit_gate.py against the REAL
production contract (fedverify/contracts/Verifier.sol :: FedVerifyJudge),
covering all of its security-critical state-mutating functions:

  submitUpdate  -- inline require(verifyProof(...)) gates the
                   submissions[currentRound][msg.sender] = ... write
  commitModel   -- the onlyAggregator MODIFIER gates modelLineage.push(...)
  slashClient   -- the onlyAggregator MODIFIER gates
                   clients[client].isSlashed = true

submitUpdate's gate is an inline require() within the function; commitModel
and slashClient are gated by a shared modifier (onlyAggregator) whose
require() lives in a separate ModifierDefinition AST node -- exercising
audit_gate.py's --gate-scope-modifier path, not just the same-function case.

For each target, asserts:
  - the honest contract: audit_gate reports all_dominate=True
  - the mutant (gate's require() removed): audit_gate either raises (gate
    text no longer found -- also a valid detection outcome) or reports
    all_dominate=False

Requires: `npm install solc` at the repo root.

Run from the project root:
    python scripts/mutation_test_judge.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from audit_gate import audit  # noqa: E402

REPO_ROOT = Path(__file__).parents[1]
CANONICAL_SOL = REPO_ROOT / "fedverify" / "contracts" / "Verifier.sol"
CONTRACT_NAME = "FedVerifyJudge"

SUBMIT_UPDATE_REQUIRE = (
    'require(\n'
    '            verifyProof(proofHash, merkleProof),\n'
    '            "FedVerify: invalid ZK proof"\n'
    '        );'
)
ONLY_AGGREGATOR_REQUIRE = (
    'require(msg.sender == aggregator, "FedVerify: caller is not aggregator");'
)

TARGETS = [
    {
        "name": "submitUpdate (inline require)",
        "function_name": "submitUpdate",
        "gate_text": "require(",
        "gate_scope_modifier": None,
        "mutation_text": "submissions[currentRound]",
        "needle": SUBMIT_UPDATE_REQUIRE,
        "replacement": "// MUTATION: ZK-proof require() gate silently dropped",
    },
    {
        "name": "commitModel (onlyAggregator modifier)",
        "function_name": "commitModel",
        "gate_text": "require(msg.sender",
        "gate_scope_modifier": "onlyAggregator",
        "mutation_text": "modelLineage.push",
        "needle": ONLY_AGGREGATOR_REQUIRE,
        "replacement": "// MUTATION: onlyAggregator require() silently dropped",
    },
    {
        "name": "slashClient (onlyAggregator modifier)",
        "function_name": "slashClient",
        "gate_text": "require(msg.sender",
        "gate_scope_modifier": "onlyAggregator",
        "mutation_text": "clients[client].isSlashed = true",
        "needle": ONLY_AGGREGATOR_REQUIRE,
        "replacement": "// MUTATION: onlyAggregator require() silently dropped",
    },
]


def _make_mutant(tmp_dir: Path, needle: str, replacement: str, tag: str) -> Path:
    source = CANONICAL_SOL.read_text(encoding="utf-8")
    if needle not in source:
        raise RuntimeError(
            f"mutation_test_judge.py's target require() text wasn't found in "
            f"{CANONICAL_SOL} -- the contract source has likely changed; "
            f"update the needle for '{tag}' in this script to match."
        )
    mutated = source.replace(needle, replacement)
    mutant_path = tmp_dir / f"Verifier_judge_mutant_{tag}.sol"
    mutant_path.write_text(mutated, encoding="utf-8")
    return mutant_path


def run_target(target: dict) -> bool:
    print(f"\n{'=' * 70}\n{target['name']}\n{'=' * 70}")

    print("  Auditing HONEST contract...")
    honest_result = audit(
        CANONICAL_SOL, CONTRACT_NAME, target["function_name"],
        target["gate_text"], target["mutation_text"], verbose=False,
        gate_scope_modifier=target["gate_scope_modifier"],
    )
    honest_ok = honest_result["all_dominate"]
    print(f"    all_dominate = {honest_ok}")

    print("  Auditing MUTATED contract (gate require() dropped)...")
    with tempfile.TemporaryDirectory() as tmp:
        mutant_path = _make_mutant(
            Path(tmp), target["needle"], target["replacement"], target["function_name"],
        )
        try:
            mutant_result = audit(
                mutant_path, CONTRACT_NAME, target["function_name"],
                target["gate_text"], target["mutation_text"], verbose=False,
                gate_scope_modifier=target["gate_scope_modifier"],
            )
            mutant_ok = mutant_result["all_dominate"]
            print(f"    all_dominate = {mutant_ok}")
            mutant_detected = not mutant_ok
        except ValueError as e:
            print(f"    audit_gate raised (gate no longer found -- also a valid detection): {e}")
            mutant_detected = True

    ok = True
    if honest_ok:
        print("  PASS: honest contract's gate dominance holds")
    else:
        print("  FAIL: honest contract's gate dominance did NOT hold -- unexpected!")
        ok = False

    if mutant_detected:
        print("  PASS: mutant's dropped gate was correctly detected")
    else:
        print("  FAIL: mutant with the gate removed still reported all_dominate=True!")
        ok = False

    return ok


def main():
    results = [run_target(t) for t in TARGETS]

    print(f"\n{'=' * 70}")
    for target, ok in zip(TARGETS, results):
        print(f"  {'PASS' if ok else 'FAIL'}: {target['name']}")
    print("=" * 70)

    overall = all(results)
    print("\nALL MUTATION TESTS PASSED" if overall else "\nSOME MUTATION TESTS FAILED")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
