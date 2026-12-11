#!/usr/bin/env python3
"""
traceability_caveats.py -- what the Dual-Layer Traceability Protocol does
NOT catch, shown on real mutants of fedverify/contracts/Verifier.sol.

Each case edits the contract into a genuinely vulnerable version, then runs
the two auditors on it:

  * TraceabilityAuditor (fedverify/security/traceability.py) -- the
    whole-contract audit run_full_pipeline.py reports as "94/94 verified".
  * audit_gate.audit (scripts/audit_gate.py) -- the targeted
    gate/mutation dominance check that mutation_test_judge.py drives.

A case reports MISSED when the vulnerable contract still passes. This is a
report, not a regression test: MISSED is the documented current behavior.

Run from the project root:
    python scripts/traceability_caveats.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))

from audit_gate import audit  # noqa: E402
from fedverify.security.traceability import TraceabilityAuditor  # noqa: E402

SOL = Path(__file__).parents[1] / "fedverify" / "contracts" / "Verifier.sol"
CONTRACT = "FedVerifyJudge"

CASES = [
    {
        "id": "C1",
        "title": "Any gate counts: dropping the replay check in submitUpdateSampled",
        "why": "An SSTORE is VERIFIED if ANY require() dominates it. The earlier "
               "'already committed' require still dominates every write, so the "
               "missing security check is invisible to the whole-contract audit.",
        "edit": ('require(!usedStatements[statementHash], "FedVerify: statement already used");',
                 "// replay check removed"),
        "gate": None,
    },
    {
        "id": "C2",
        "title": "No notion of WHO may call: onlyAggregator removed from setAuditParams",
        "why": "setAuditParams keeps its range-check require(), which dominates the "
               "writes, so anyone may now set the audit probability to 0 and the "
               "audit still passes. The auditor checks that a gate exists, not that "
               "it is the right gate.",
        "edit": ("function setAuditParams(uint256 probabilityBps, uint256 windowBlocks) external onlyAggregator {",
                 "function setAuditParams(uint256 probabilityBps, uint256 windowBlocks) external {"),
        "gate": None,
    },
    {
        "id": "C3",
        "title": "An ungated ETH drain (no storage write)",
        "why": "FIXED: the auditor used to treat only SSTORE as an effect, so a function "
               "that just transfers the whole balance produced no audit rows and "
               "passed. CALL/CALLCODE/DELEGATECALL/CREATE/CREATE2/SELFDESTRUCT are now "
               "audited too, and an ungated one fails the verdict.",
        "edit": ("    /// @notice Tune the audit probability (basis points) and answer window",
                 "    function drain() external { payable(msg.sender).transfer(address(this).balance); }\n\n"
                 "    /// @notice Tune the audit probability (basis points) and answer window"),
        "gate": None,
    },
    {
        "id": "C4",
        "title": "Gate moved after the write in submitUpdate (tests the dominance analysis itself)",
        "why": "Harmless at runtime (the later revert undoes the write), which makes it "
               "the cleanest probe of the CFG analysis. Before scripts/evm_paths.py the "
               "targeted audit_gate PASSED this: internal-call returns were unresolved, "
               "the write's block looked unreachable, and an unreachable block counted "
               "as dominated by every gate. It now fails. The whole-contract audit still "
               "passes because the modifier's require()s precede the write (see C1).",
        "edit": (
            '        require(\n'
            '            verifyProof(proofHash, merkleProof),\n'
            '            "FedVerify: invalid ZK proof"\n'
            '        );\n',
            '',
        ),
        "move_after_record": True,
        "gate": ("submitUpdate", "verifyProof(proofHash", "submissions[currentRound]", None),
    },
    {
        "id": "C5",
        "title": "A gate that checks nothing: a trivially-true require() replaces the SNARK check",
        "why": "Dominance is structural. A require() on a condition that is always "
               "true still compiles to a JUMPI with a revert branch in front of the "
               "write, so both auditors pass a function that verifies nothing. "
               "The analysis proves ordering, not what the condition checks.",
        "edit": (
            '        require(\n'
            '            snarkVerifier.verifyProof(pA, pB, pC, pubSignals),\n'
            '            "FedVerify: invalid SNARK proof"\n'
            '        );\n\n'
            '        bytes32 proofHash',
            '        require(pA.length == 2, "FedVerify: invalid SNARK proof");\n\n'
            '        bytes32 proofHash',
        ),
        "gate": ("submitUpdateWithSnarkProof", "FedVerify: invalid SNARK proof", "submissions[currentRound]", None),
    },
]


def make_mutant(case, tmp: Path) -> Path:
    src = SOL.read_text(encoding="utf-8")
    old, new = case["edit"]
    assert src.count(old) >= 1, f"{case['id']}: edit anchor not found"
    src = src.replace(old, new, 1)
    if case.get("move_after_record"):
        # Re-insert the removed require() right after submitUpdate's write.
        i = src.index("// 3. Record submission")
        j = src.index("});\n", i) + len("});\n")
        src = src[:j] + case["edit"][0] + src[j:]
    out = tmp / f"Verifier_{case['id']}.sol"
    out.write_text(src, encoding="utf-8")
    return out


def run_whole(path: Path) -> str:
    aud = TraceabilityAuditor(verbose=False)
    res = aud.verify_integrity(aud.generate_audit_table(str(path)))
    return f"{'PASS' if res['is_valid'] else 'FAIL'} ({res['verified']}/{res['total']})"


def run_targeted(path: Path, gate) -> str:
    fn, gate_text, mutation_text, modifier = gate
    try:
        r = audit(path, CONTRACT, fn, gate_text, mutation_text, verbose=False, gate_scope_modifier=modifier)
        return "PASS" if r["all_dominate"] else "FAIL (gate does not dominate)"
    except ValueError as e:
        return f"FAIL (gate not found: {str(e)[:60]})"


def main():
    print("Baseline (unmodified Verifier.sol):", run_whole(SOL))
    missed = 0
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for case in CASES:
            path = make_mutant(case, tmp)
            whole = run_whole(path)
            targeted = run_targeted(path, case["gate"]) if case["gate"] else "n/a"
            caught = whole.startswith("FAIL") and (targeted == "n/a" or targeted.startswith("FAIL"))
            missed += not whole.startswith("FAIL")
            print(f"\n[{case['id']}] {case['title']}")
            print(f"    whole-contract audit : {whole}")
            print(f"    targeted audit_gate  : {targeted}")
            print(f"    verdict              : {'caught' if caught else 'MISSED by the whole-contract audit'}")
            print(f"    why                  : {case['why']}")
    print(f"\n{missed}/{len(CASES)} mutants pass the whole-contract audit that the pipeline reports.")


if __name__ == "__main__":
    main()
