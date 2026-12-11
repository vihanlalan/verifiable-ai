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
    # --- Proof of sampling. These functions have several require()s each,
    # so gate_text names the specific one: audit_gate checks the FIRST
    # require() whose text contains gate_text, and a generic "require("
    # would keep matching a surviving sibling after the mutation.
    {
        "name": "respondToAudit (Groth16 verifyProof)",
        "function_name": "respondToAudit",
        "gate_text": "snarkVerifier.verifyProof",
        "gate_scope_modifier": None,
        "mutation_text": "c.resolved = true",
        "needle": (
            'require(\n'
            '            snarkVerifier.verifyProof(pA, pB, pC, pubSignals),\n'
            '            "FedVerify: invalid SNARK proof"\n'
            '        );'
        ),
        "replacement": "// MUTATION: SNARK verification dropped",
    },
    {
        "name": "respondToAudit (committed statement)",
        "function_name": "respondToAudit",
        "gate_text": "c.statementHash",
        "gate_scope_modifier": None,
        "mutation_text": "c.resolved = true",
        "needle": (
            'require(\n'
            '            keccak256(abi.encodePacked(pubSignals)) == c.statementHash,\n'
            '            "FedVerify: not the committed statement"\n'
            '        );'
        ),
        "replacement": "// MUTATION: statement-hash check dropped",
    },
    {
        "name": "submitUpdateSampled (statement replay)",
        "function_name": "submitUpdateSampled",
        "gate_text": "!usedStatements",
        "gate_scope_modifier": None,
        "mutation_text": "c.statementHash = statementHash",
        "needle": 'require(!usedStatements[statementHash], "FedVerify: statement already used");',
        "replacement": "// MUTATION: replay check dropped",
    },
    {
        "name": "submitUpdateSampled (round model binding)",
        "function_name": "submitUpdateSampled",
        "gate_text": "pubSignals[1] == w0",
        "gate_scope_modifier": None,
        "mutation_text": "c.statementHash = statementHash",
        "needle": 'require(pubSignals[1] == w0, "FedVerify: statement not from current model");',
        "replacement": "// MUTATION: w0Commit binding dropped",
    },
    {
        "name": "drawAudit (randomness block mined)",
        "function_name": "drawAudit",
        "gate_text": "block.number > randomnessBlock",
        "gate_scope_modifier": None,
        "mutation_text": "c.selected = selected",
        "needle": 'require(block.number > randomnessBlock, "FedVerify: randomness block not mined yet");',
        "replacement": "// MUTATION: randomness-block check dropped",
    },
    {
        "name": "slashUnansweredAudit (deadline passed)",
        "function_name": "slashUnansweredAudit",
        "gate_text": "block.number > c.deadlineBlock",
        "gate_scope_modifier": None,
        "mutation_text": "info.isSlashed = true",
        "needle": 'require(block.number > c.deadlineBlock, "FedVerify: audit deadline not reached");',
        "replacement": "// MUTATION: deadline check dropped",
    },
    {
        "name": "setRoundModelCommit (onlyAggregator modifier)",
        "function_name": "setRoundModelCommit",
        "gate_text": "require(msg.sender",
        "gate_scope_modifier": "onlyAggregator",
        "mutation_text": "roundModelCommit[currentRound] = w0Commit",
        "needle": ONLY_AGGREGATOR_REQUIRE,
        "replacement": "// MUTATION: onlyAggregator require() silently dropped",
    },
    # --- Bypass mutants: the gate stays in the source (so audit_gate still
    # finds it) but becomes skippable. Deleting a gate is caught by text
    # search alone; only these exercise the control-flow analysis, and a
    # raise ("gate not found") counts as a FAILURE here.
    {
        "name": "submitUpdate (gate made conditional -- bypassable)",
        "function_name": "submitUpdate",
        "gate_text": "verifyProof(proofHash",
        "gate_scope_modifier": None,
        "mutation_text": "submissions[currentRound]",
        "needle": SUBMIT_UPDATE_REQUIRE,
        "replacement": (
            'if (spectralScore != 7) {\n'
            '            require(verifyProof(proofHash, merkleProof), "FedVerify: invalid ZK proof");\n'
            '        }'
        ),
        "bypass": True,
    },
    {
        "name": "respondToAudit (SNARK check made conditional -- bypassable)",
        "function_name": "respondToAudit",
        "gate_text": "snarkVerifier.verifyProof",
        "gate_scope_modifier": None,
        "mutation_text": "c.resolved = true",
        "needle": (
            'require(\n'
            '            snarkVerifier.verifyProof(pA, pB, pC, pubSignals),\n'
            '            "FedVerify: invalid SNARK proof"\n'
            '        );'
        ),
        "replacement": (
            'if (pA[0] != 7) {\n'
            '            require(snarkVerifier.verifyProof(pA, pB, pC, pubSignals), "FedVerify: invalid SNARK proof");\n'
            '        }'
        ),
        "bypass": True,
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


def run_target(target: dict, optimize: bool, via_ir: bool = False) -> bool:
    mode = f"optimizer={'ON' if optimize else 'OFF'}" + (" viaIR" if via_ir else "")
    print(f"\n{'=' * 70}\n{target['name']}  [{mode}]\n{'=' * 70}")

    print("  Auditing HONEST contract...")
    honest_result = audit(
        CANONICAL_SOL, CONTRACT_NAME, target["function_name"],
        target["gate_text"], target["mutation_text"], verbose=False,
        gate_scope_modifier=target["gate_scope_modifier"],
        optimize=optimize, via_ir=via_ir,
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
                optimize=optimize, via_ir=via_ir,
            )
            mutant_ok = mutant_result["all_dominate"]
            print(f"    all_dominate = {mutant_ok}")
            mutant_detected = not mutant_ok
        except ValueError as e:
            if target.get("bypass"):
                print(f"    audit_gate raised, but a bypass mutant keeps its gate -- not a detection: {e}")
                mutant_detected = False
            else:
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
    # Phase 5.1: prove the dominance analysis holds not just on unoptimized
    # bytecode (the default, safest case) but also under solc's optimizer
    # -- exactly the setting where compiler-introduced inlining/dead-code
    # elimination could plausibly break a naive source-map assumption.
    modes = [
        {"optimize": False, "via_ir": False},
        {"optimize": True, "via_ir": False},
        # NOT YET SUPPORTED: {"optimize": True, "via_ir": True}. Under
        # --via-ir, solc 0.8.x attributes every JUMPI's source-map entry to
        # the whole contract range, so audit_gate's source-map-based gate
        # localization finds no JUMPI inside the require() and raises on the
        # HONEST contract. Supporting via-IR needs a different localization
        # strategy (e.g. matching the revert-reason string's PUSH data to its
        # guarding JUMPI). Until then paper/main.tex Table 1's via-IR rows are
        # not reproduced by this script.
    ]

    all_results = {}
    for mode in modes:
        key = f"optimize={mode['optimize']},via_ir={mode['via_ir']}"
        all_results[key] = [run_target(t, **mode) for t in TARGETS]

    print(f"\n{'=' * 70}")
    for key, results in all_results.items():
        print(f"  [{key}]")
        for target, ok in zip(TARGETS, results):
            print(f"    {'PASS' if ok else 'FAIL'}: {target['name']}")
    print("=" * 70)

    overall = all(ok for results in all_results.values() for ok in results)
    print("\nALL MUTATION TESTS PASSED (optimizer OFF and ON)" if overall else "\nSOME MUTATION TESTS FAILED")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
