"""
fedverify/security/traceability.py

Dual-Layer Translation Validation -- Novelty 3 of the FedVerify 2.0
blueprint (Formal Invariant 1: Strict Guard Dominance Theorem).

This module previously *simulated* the AST-to-bytecode traceability check:
a regex parser invented "IR instructions" for whatever construct it matched
and a running byte counter stood in for real bytecode offsets, so
`verify_integrity` could only ever fail if a hash string was empty -- it
had no actual relationship to the compiled contract.

It has been replaced with a thin, backward-compatible wrapper around the
REAL implementation that already exists in scripts/ (traceability.py,
gate_dominance.py), which:

  - compiles the contract with real solc (scripts/compile_to_combined.js)
    to get the real AST, real runtime bytecode, and real source map;
  - disassembles the real bytecode opcode-by-opcode (respecting PUSH1..32
    immediate-data widths);
  - decodes the real (compressed, field-inheriting) solc source map;
  - builds each function's real basic-block CFG and computes real
    iterative dominator sets;
  - checks the blueprint's Formal Invariant 1 for every SSTORE reachable
    in a function: it must be dominated by that function's require()
    JUMPI, i.e. NO execution path can reach the state mutation without
    first passing the security check.

scripts/mutation_test_judge.py proves this has real detection power: it
correctly flags a mutant with the require() gate silently removed, on the
production FedVerifyJudge contract (inline require() and modifier-gated
functions alike), with the optimizer off and on.

Requires the Node/solc toolchain (`npm install` at the repo root). Unlike
the old module, this one does NOT silently degrade to a fake analysis if
the toolchain is missing -- it raises.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

_SCRIPTS_DIR = Path(__file__).parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from traceability import (  # noqa: E402  (scripts/traceability.py -- real srcmap/AST tooling)
    decode_srcmap, build_pc_index, source_range_to_pc_set,
    parse_src, walk_ast,
)
from gate_dominance import (  # noqa: E402  (scripts/gate_dominance.py -- disassembler)
    disassemble, JUMPI as _JUMPI,
)
from evm_paths import GateChecker  # noqa: E402  (scripts/evm_paths.py -- context-sensitive CFG)

SSTORE = 0x55
# opcode -> (mnemonic, audit construct type)
_EFFECTS = {
    0x55: ("SSTORE", "state_mutation"),
    0xF0: ("CREATE", "external_effect"),
    0xF1: ("CALL", "external_effect"),
    0xF2: ("CALLCODE", "external_effect"),
    0xF4: ("DELEGATECALL", "external_effect"),
    0xF5: ("CREATE2", "external_effect"),
    0xFF: ("SELFDESTRUCT", "external_effect"),
}
_COMPILE_SCRIPT = _SCRIPTS_DIR / "compile_to_combined.js"
_REPO_ROOT = Path(__file__).parents[2]


@dataclass
class BytecodeMapping:
    """One row of the traceability audit table."""
    source_line: int
    ast_node_id: int
    construct_type: str            # "require" | "state_mutation"
    raw_source: str
    function_context: str
    evm_opcode: str
    bytecode_offset: int
    frontend_hash: str              # SHA-256(AST src range || node id)
    backend_hash: str               # SHA-256(bytecode offset || CFG block)
    integrity_status: str           # "VERIFIED" | "BROKEN" | "UNGATED"
    reason: str = ""


def _hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
    return h.hexdigest()


def _compile(sol_path: str, optimize: bool = False, via_ir: bool = False) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "combined.json"
        cmd = ["node", str(_COMPILE_SCRIPT), str(sol_path), str(out_path)]
        if optimize:
            cmd.append("--optimize")
        if via_ir:
            cmd.append("--via-ir")
        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=str(_REPO_ROOT),
        )
        if result.returncode != 0:
            raise RuntimeError(
                "solc compilation failed (run `npm install` at the repo "
                f"root if the toolchain isn't set up):\n{result.stderr}"
            )
        return json.loads(out_path.read_text())


def _first_contract_key(combined: dict, sol_path: str) -> str:
    file_name = os.path.basename(sol_path)
    for key in combined["contracts"]:
        if key.startswith(file_name + ":"):
            return key
    raise ValueError(f"No contract found for {file_name} in compiled output")


class TraceabilityAuditor:
    """
    Formal, CFG-dominance-based traceability auditor (Novelty 3). Public
    interface (generate_audit_table / verify_integrity / print_audit_table /
    export_json / to_dataframe) matches the old regex-based version, so
    existing call sites (fedverify/experiments/run_full_pipeline.py) work
    unmodified.

    Scope: auto-detects `require(...)` gates both inline in a function's own
    body AND inside any modifier the function applies (e.g. `onlyAggregator`)
    -- a function with NEITHER is reported "UNGATED" and fails the overall
    verdict (fail-closed). Not handled: gates enforced via a free function
    call rather than require()/a modifier, and multi-hop modifier chains
    that themselves call further modifiers -- scripts/audit_gate.py's
    --gate-scope-modifier is the fallback for a hand-specified case this
    auto-detector gets wrong.
    """

    def __init__(self, verbose: bool = True, optimize: bool = False, via_ir: bool = False):
        self.verbose = verbose
        self.optimize = optimize
        self.via_ir = via_ir

    def generate_audit_table(self, sol_path: str) -> List[BytecodeMapping]:
        if self.verbose:
            mode = f"optimizer={'ON' if self.optimize else 'OFF'}" + (" viaIR" if self.via_ir else "")
            print(f"\n  +- Traceability Protocol -- compiling {os.path.basename(sol_path)} ({mode}) ------")

        combined = _compile(sol_path, optimize=self.optimize, via_ir=self.via_ir)
        contract_key = _first_contract_key(combined, sol_path)
        contract_data = combined["contracts"][contract_key]
        bin_runtime = contract_data["bin-runtime"]
        srcmap_entries = decode_srcmap(contract_data["srcmap-runtime"])
        instr_to_pc, pc_to_instr = build_pc_index(bin_runtime)
        instrs = disassemble(bin_runtime)

        file_name = os.path.basename(sol_path)
        ast_root = combined["sources"][file_name]["AST"]
        source_bytes = Path(sol_path).read_bytes()

        function_nodes = []

        def _collect(n):
            if n.get("nodeType") == "FunctionDefinition" and n.get("body") is not None:
                function_nodes.append(n)

        walk_ast(ast_root, _collect)

        modifiers_by_name = {}

        def _collect_modifiers(n):
            if n.get("nodeType") == "ModifierDefinition":
                modifiers_by_name[n.get("name")] = n

        walk_ast(ast_root, _collect_modifiers)

        table: List[BytecodeMapping] = []
        # One context-sensitive CFG for the whole runtime code: internal
        # calls/returns are resolved, so "every path from PC 0 to this
        # SSTORE passes a gate" is checked on real paths, fail-closed.
        checker = GateChecker(bin_runtime)

        for func in function_nodes:
            fname = func.get("name") or "constructor"
            f_start, f_len, f_idx = parse_src(func["src"])
            func_pcs = source_range_to_pc_set(f_start, f_len, f_idx, srcmap_entries, instr_to_pc)
            if not func_pcs:
                continue

            # ---- gates: inline require() calls within this function, PLUS
            # require() calls inside any modifier this function applies
            # (Solidity inlines a modifier's require() into the calling
            # function's bytecode, so the JUMPI genuinely lives in this
            # function's CFG even though the AST node for it sits inside
            # the ModifierDefinition, not this FunctionDefinition) ----
            # Two source-level gate idioms compile to the same JUMPI-guards-
            # REVERT CFG shape and are both treated as gates: `require(cond,
            # ...)` and `if (!cond) revert CustomError(...);` (Solidity
            # >=0.8.4's cheaper custom-error idiom -- the REVERT differs
            # only in payload, PUSH4(selector) instead of an ABI-encoded
            # string, and the IfStatement's condition supplies the JUMPI
            # exactly like require()'s does).
            def _make_require_collector(sink):
                def _collect_requires(n):
                    if n.get("nodeType") == "FunctionCall":
                        expr = n.get("expression", {})
                        if expr.get("nodeType") == "Identifier" and expr.get("name") == "require":
                            sink.append(n)
                return _collect_requires

            def _contains_revert(node) -> bool:
                found = []

                def _visit(n):
                    if n.get("nodeType") == "RevertStatement":
                        found.append(n)

                walk_ast(node, _visit)
                return bool(found)

            def _make_custom_error_collector(sink):
                def _collect_if_revert(n):
                    if n.get("nodeType") == "IfStatement":
                        true_body = n.get("trueBody")
                        false_body = n.get("falseBody")
                        if (true_body and _contains_revert(true_body)) or (
                            false_body and _contains_revert(false_body)
                        ):
                            sink.append(n)
                return _collect_if_revert

            gate_nodes = []
            walk_ast(func.get("body", {}), _make_require_collector(gate_nodes))
            walk_ast(func.get("body", {}), _make_custom_error_collector(gate_nodes))

            for mod_inv in func.get("modifiers", []):
                mod_name = (mod_inv.get("modifierName") or {}).get("name")
                mod_def = modifiers_by_name.get(mod_name)
                if mod_def is not None:
                    walk_ast(mod_def.get("body", {}), _make_require_collector(gate_nodes))
                    walk_ast(mod_def.get("body", {}), _make_custom_error_collector(gate_nodes))

            gate_jumpi_pcs = []
            for g in gate_nodes:
                gs, gl, gf = parse_src(g["src"])
                gpcs = source_range_to_pc_set(gs, gl, gf, srcmap_entries, instr_to_pc)
                jumpis = sorted(i.pc for i in instrs if i.pc in gpcs and i.opcode == _JUMPI)
                snippet = source_bytes[gs:gs + gl].decode("utf-8", errors="replace")
                gate_jumpi_pcs.extend(jumpis)
                status = "VERIFIED" if jumpis else "BROKEN"
                gate_kind = "require" if g.get("nodeType") == "FunctionCall" else "if_revert_custom_error"
                reason = "" if jumpis else f"{gate_kind} resolved to no JUMPI in bytecode (possibly eliminated)"
                table.append(BytecodeMapping(
                    source_line=source_bytes[:gs].count(b"\n") + 1,
                    ast_node_id=g["id"], construct_type=gate_kind,
                    raw_source=snippet[:80], function_context=fname,
                    evm_opcode="JUMPI", bytecode_offset=jumpis[0] if jumpis else -1,
                    frontend_hash=_hash(gs, gl, g["id"]),
                    backend_hash=_hash(jumpis),
                    integrity_status=status, reason=reason,
                ))

            # ---- effects: every SSTORE, and every instruction that can
            # move ETH or run foreign code with this contract's authority
            # (CALL/CALLCODE/DELEGATECALL/CREATE/CREATE2/SELFDESTRUCT),
            # attributed to the function. Auditing SSTORE alone missed an
            # unrestricted `transfer(address(this).balance)` entirely
            # (scripts/traceability_caveats.py, case C3). STATICCALL cannot
            # change state and is not an effect. ----

            # Restrict to SSTOREs the source map actually attributes to THIS
            # function's own source text (func_pcs), not merely "somewhere
            # inside [lo,hi]" -- Solidity emits shared internal subroutines
            # (e.g. a mapping-slot store helper) that sit physically between
            # a function's own PCs but belong to no single caller's source;
            # including them here would misattribute one function's SSTORE
            # to every other function whose PC range happens to straddle it,
            # and would make a REMOVED gate in this function look covered by
            # another function's still-intact gate.
            effect_pcs = sorted((i.pc, i.opcode) for i in instrs if i.pc in func_pcs and i.opcode in _EFFECTS)
            for spc, effect_op in effect_pcs:
                effect_name, construct = _EFFECTS[effect_op]
                mblock = checker.g.block_of.get(spc)
                if gate_jumpi_pcs:
                    verdict = checker.check(gate_jumpi_pcs, spc)
                    status = "VERIFIED" if verdict.status == "PROTECTED" else "BROKEN"
                    reason = "" if status == "VERIFIED" else f"{verdict.status}: {verdict.reason}"
                else:
                    status, reason = "UNGATED", (
                        "no require() gate found in this function's own "
                        f"body or in any modifier it applies -- this {effect_name} "
                        "is genuinely unprotected by this analysis"
                    )
                table.append(BytecodeMapping(
                    source_line=0, ast_node_id=-1, construct_type=construct,
                    raw_source=f"{effect_name} @0x{spc:x}", function_context=fname,
                    evm_opcode=effect_name, bytecode_offset=spc,
                    frontend_hash=_hash(spc, fname),
                    backend_hash=_hash(spc, mblock),
                    integrity_status=status, reason=reason,
                ))

        if self.verbose:
            print(f"  |  {len(table)} audit entries generated")
            print(f"  +--------------------------------------------\n")
        return table

    def verify_integrity(self, audit_table: List[BytecodeMapping]) -> Dict:
        """
        Real pass/fail, fail-closed: PASS iff every `require` entry resolved
        to a real JUMPI (wasn't dead-code-eliminated) AND every
        state_mutation entry is dominance-VERIFIED. Both BROKEN (a gate
        exists somewhere in the function but doesn't dominate this SSTORE)
        and UNGATED (no inline gate found at all -- either genuinely
        unprotected, or protected only by a modifier this generic
        auto-detector doesn't inspect) fail the verdict: an auditor that
        treated "I couldn't find a gate" as equivalent to "verified safe"
        would miss exactly the bypass this tool exists to catch. A function
        that's legitimately modifier-gated will report UNGATED here and
        needs scripts/audit_gate.py --gate-scope-modifier for a true PASS.
        """
        verified = sum(1 for e in audit_table if e.integrity_status == "VERIFIED")
        broken = [e for e in audit_table if e.integrity_status == "BROKEN"]
        ungated = [e for e in audit_table if e.integrity_status == "UNGATED"]

        result = {
            "is_valid": len(broken) == 0 and len(ungated) == 0,
            "total": len(audit_table),
            "verified": verified,
            "broken": len(broken),
            "ungated": len(ungated),
            "details": [
                {"source_line": e.source_line, "construct": e.construct_type,
                 "function": e.function_context, "reason": e.reason}
                for e in broken + ungated
            ],
            "certificate_hash": _hash(*[
                (e.construct_type, e.function_context, e.bytecode_offset, e.integrity_status)
                for e in sorted(audit_table, key=lambda e: (e.function_context, e.bytecode_offset))
            ]),
        }

        if self.verbose:
            status = "OK PASSED" if result["is_valid"] else "FAIL FAILED"
            print(f"\n  +- Traceability Integrity Check ------------------")
            print(f"  |  Status    : {status}")
            print(f"  |  Total     : {result['total']} entries")
            print(f"  |  Verified  : {result['verified']}")
            print(f"  |  Broken    : {result['broken']}")
            print(f"  |  Ungated   : {result['ungated']}")
            for d in result["details"]:
                print(f"  |  WARN {d['function']}: {d['reason']}")
            print(f"  +--------------------------------------------\n")

        return result

    def print_audit_table(self, audit_table: List[BytecodeMapping]) -> None:
        print(f"\n  {'=' * 110}")
        print(f"  DUAL-LAYER TRACEABILITY PROTOCOL (DOMINANCE-VERIFIED) -- AUDIT TABLE")
        print(f"  {'=' * 110}")
        print(f"  {'Function':<20} {'Construct':<16} {'EVM Opcode':<12} {'Offset':<10} {'Status':<10}")
        print(f"  {'-' * 110}")

        for entry in audit_table:
            status_icon = "OK" if entry.integrity_status == "VERIFIED" else "FAIL" if entry.integrity_status == "BROKEN" else "WARN"
            print(f"  {entry.function_context:<20} {entry.construct_type:<16} "
                  f"{entry.evm_opcode:<12} {entry.bytecode_offset:<10} "
                  f"{status_icon} {entry.integrity_status:<10}")

        print(f"  {'-' * 110}")
        print(f"  Total entries: {len(audit_table)}")
        print(f"  {'=' * 110}\n")

    def to_dataframe(self, audit_table: List[BytecodeMapping]):
        if not HAS_PANDAS:
            print("  [Traceability] pandas not installed -- returning dict list")
            return [asdict(entry) for entry in audit_table]
        return pd.DataFrame([asdict(entry) for entry in audit_table])

    def export_json(self, audit_table: List[BytecodeMapping], path: str) -> None:
        records = [asdict(entry) for entry in audit_table]
        with open(path, "w") as f:
            json.dump(records, f, indent=2)
        if self.verbose:
            print(f"  [Traceability] Audit table exported to {path}")
