#!/usr/bin/env python3
"""
audit_gate.py -- General-purpose, dominance-based security-gate auditor.

traceability.py's original B1/B2 verdict (PC-range overlap + shared storage
slot) was built for the two-function case: a verification function
(verifyGradient) that sets a flag, and a SEPARATE update function
(updateGlobalModel) gated by that flag. It doesn't directly apply to
FedVerifyJudge's submitUpdate, where the require() gate and the state
mutation it protects live in the SAME function -- there is no second
function whose PC range you could even compare it against.

gate_dominance.py already solves the general version of this problem
correctly: build the function's basic-block CFG from real disassembled
bytecode and real solc source maps, then check whether the gate's block
DOMINATES the mutation's block -- this works whether the gate and mutation
are in the same function or (via traceability.py's coarser check) different
ones. This script is the single, contract-agnostic CLI entry point for that
approach, replacing "PC overlap + shared storage slot" with the one
principled analysis for any contract/function/gate/mutation triple.

Usage:
    python audit_gate.py <contract.sol> <ContractName> <function_name> \\
        --gate-text "require(verifyProof" \\
        --mutation-text "submissions[currentRound]"

    # Gate enforced by a MODIFIER rather than an inline require() --
    # e.g. `function commitModel(...) external onlyAggregator { ... }`.
    # Solidity inlines the modifier's require() into the function's
    # bytecode, but the source map still attributes those instructions to
    # the MODIFIER's own source location, not the function's -- so the
    # gate must be searched for within the modifier's AST subtree, not
    # the function's. --gate-scope-modifier tells the tool where to look;
    # the numeric PC range used for CFG/dominance analysis still comes
    # from the function (modifier-inlined PCs fall inside it regardless
    # of which source range "owns" them).
    python audit_gate.py <contract.sol> <ContractName> commitModel \\
        --gate-text "require(msg.sender" --gate-scope-modifier onlyAggregator \\
        --mutation-text "modelLineage.push"

Finds the FIRST `require(...)` FunctionCall whose source text contains
--gate-text (within the function, or within --gate-scope-modifier's body
if given), and the first Assignment/UnaryOperation/push()-FunctionCall
whose source text contains --mutation-text within the given function;
maps both to bytecode PCs; and reports whether the gate dominates the
mutation.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from traceability import (  # noqa: E402
    decode_srcmap, build_pc_index, source_range_to_pc_set,
    find_function_nodes, parse_src, walk_ast,
)
from gate_dominance import disassemble, check_gate_dominance  # noqa: E402

REPO_ROOT = Path(__file__).parents[1]
COMPILE_SCRIPT = Path(__file__).parent / "compile_to_combined.js"

JUMPI = 0x57
SSTORE = 0x55


def compile_contract(sol_path: Path, optimize: bool = False, via_ir: bool = False) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "combined.json"
        cmd = ["node", str(COMPILE_SCRIPT), str(sol_path), str(out_path)]
        if optimize:
            cmd.append("--optimize")
        if via_ir:
            cmd.append("--via-ir")
        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=str(REPO_ROOT),
        )
        if result.returncode != 0:
            raise RuntimeError(f"solc compilation failed:\n{result.stderr}")
        return json.loads(out_path.read_text())


def find_modifier_nodes(ast, names):
    """Analogue of traceability.find_function_nodes, for ModifierDefinition
    nodes (modifiers live as separate top-level-ish AST nodes, not inside
    the FunctionDefinition of whatever function applies them)."""
    found = []

    def visit(n):
        if n.get("nodeType") == "ModifierDefinition" and n.get("name") in names:
            found.append(n)

    walk_ast(ast, visit)
    return found


def find_node_by_text(ast, scope_name: str, node_types, text_fragment: str,
                       source_bytes: bytes, scope_kind: str = "function"):
    """Finds the first AST node whose nodeType is in `node_types` (a str or
    iterable of str) within the given scope, whose corresponding source
    text contains `text_fragment`.

    scope_kind="function" searches inside a FunctionDefinition named
    scope_name; scope_kind="modifier" searches inside a ModifierDefinition
    named scope_name instead -- needed because Solidity inlines a
    modifier's require() into the calling function's bytecode, but the AST
    node for that require() lives inside the ModifierDefinition, not
    inside the function that uses it.

    solc's AST `src` offsets are byte offsets into the UTF-8-encoded source,
    not character offsets -- slicing a decoded Python str with them silently
    misaligns as soon as the file contains any multi-byte character (this
    contract's box-drawing comment dividers, "->", etc). Slice the raw bytes
    instead and only decode for the substring match / display.
    """
    if isinstance(node_types, str):
        node_types = {node_types}
    else:
        node_types = set(node_types)

    if scope_kind == "modifier":
        scope_nodes = find_modifier_nodes(ast, {scope_name})
        if not scope_nodes:
            raise ValueError(f"modifier '{scope_name}' not found")
    else:
        scope_nodes = find_function_nodes(ast, {scope_name})
        if not scope_nodes:
            raise ValueError(f"function '{scope_name}' not found")
    scope = scope_nodes[0]

    text_fragment_bytes = text_fragment.encode("utf-8")
    matches = []

    def visit(n):
        if n.get("nodeType") in node_types:
            s, l, f = parse_src(n["src"])
            snippet_bytes = source_bytes[s:s + l]
            if text_fragment_bytes in snippet_bytes:
                matches.append(n)

    walk_ast(scope, visit)
    if not matches:
        raise ValueError(
            f"no node of type {node_types} containing '{text_fragment}' "
            f"found inside {scope_kind} {scope_name}()"
        )
    return matches[0]


MUTATION_NODE_TYPES = ("Assignment", "UnaryOperation", "FunctionCall")


def audit(sol_path: Path, contract_name: str, function_name: str,
          gate_text: str, mutation_text: str, verbose: bool = True,
          gate_scope_modifier: str = None, optimize: bool = False,
          via_ir: bool = False) -> dict:
    combined = compile_contract(sol_path, optimize=optimize, via_ir=via_ir)
    source_bytes = sol_path.read_bytes()
    file_name = sol_path.name
    contract_key = f"{file_name}:{contract_name}"

    contract_data = combined["contracts"][contract_key]
    bin_runtime = contract_data["bin-runtime"]
    srcmap_entries = decode_srcmap(contract_data["srcmap-runtime"])
    instr_to_pc, _ = build_pc_index(bin_runtime)
    instrs = disassemble(bin_runtime)
    ast = combined["sources"][file_name]["AST"]

    if gate_scope_modifier:
        gate_node = find_node_by_text(
            ast, gate_scope_modifier, "FunctionCall", gate_text, source_bytes,
            scope_kind="modifier",
        )
    else:
        gate_node = find_node_by_text(
            ast, function_name, "FunctionCall", gate_text, source_bytes,
            scope_kind="function",
        )
    # Mutation node types cover: `x = y` (Assignment), `x++`/`x--`
    # (UnaryOperation), and `arr.push(x)` (a FunctionCall whose expression
    # is a MemberAccess named "push") -- all three are how FedVerifyJudge
    # actually performs its storage writes.
    mut_node = find_node_by_text(
        ast, function_name, MUTATION_NODE_TYPES, mutation_text, source_bytes,
        scope_kind="function",
    )

    gs, gl, gf = parse_src(gate_node["src"])
    ms, ml, mf = parse_src(mut_node["src"])

    gate_pcs = source_range_to_pc_set(gs, gl, gf, srcmap_entries, instr_to_pc)
    mut_pcs = source_range_to_pc_set(ms, ml, mf, srcmap_entries, instr_to_pc)

    gate_candidates = sorted(i.pc for i in instrs if i.pc in gate_pcs and i.opcode == JUMPI)
    mut_candidates = sorted(i.pc for i in instrs if i.pc in mut_pcs and i.opcode == SSTORE)

    gate_text_decoded = source_bytes[gs:gs + gl].decode("utf-8", errors="replace")
    mut_text_decoded = source_bytes[ms:ms + ml].decode("utf-8", errors="replace")

    if not gate_candidates:
        raise ValueError(
            f"no JUMPI found in the bytecode range of the matched require() "
            f"(source: {gate_text_decoded!r}) -- the gate may have been "
            f"optimized away, or --gate-text matched the wrong node"
        )
    if not mut_candidates:
        raise ValueError(
            f"no SSTORE found in the bytecode range of the matched assignment "
            f"(source: {mut_text_decoded!r}) -- the mutation may target "
            f"memory/calldata rather than storage, or --mutation-text matched "
            f"the wrong node"
        )

    all_dominate = True
    per_mutation = []
    for mut_pc in mut_candidates:
        r = check_gate_dominance(
            str(_write_temp_combined(combined)), contract_key,
            function_name, gate_candidates[0], mut_pc,
        )
        per_mutation.append({"mutation_pc": mut_pc, **r})
        if not r["dominates"]:
            all_dominate = False

    verdict = {
        "gate_source": gate_text_decoded,
        "mutation_source": mut_text_decoded,
        "gate_pcs_checked": gate_candidates,
        "mutation_pcs_checked": mut_candidates,
        "per_mutation": per_mutation,
        "all_dominate": all_dominate,
    }

    if verbose:
        print(f"\n  Gate     : {verdict['gate_source'][:80]}")
        print(f"  Mutation : {verdict['mutation_source'][:80]}")
        print(f"  Gate JUMPI PC        : {gate_candidates[0]}")
        print(f"  Mutation SSTORE PCs  : {mut_candidates}")
        for pm in per_mutation:
            status = "DOMINATES" if pm["dominates"] else "DOES NOT DOMINATE"
            dyn = " (unresolved dynamic jumps present)" if pm["unresolved_dynamic_jumps"] else ""
            print(f"    PC {pm['mutation_pc']}: {status}{dyn}")
        print(f"\n  VERDICT: {'PASS -- gate dominates every write' if all_dominate else 'FAIL -- at least one write is reachable without passing the gate'}")

    return verdict


_tmp_combined_cache = {}


def _write_temp_combined(combined: dict) -> Path:
    """check_gate_dominance takes a file path, not a dict -- cache one temp
    file per process so we don't re-write it for every mutation candidate."""
    key = id(combined)
    if key not in _tmp_combined_cache:
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(combined, f)
        f.close()
        _tmp_combined_cache[key] = Path(f.name)
    return _tmp_combined_cache[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sol_path", type=Path)
    parser.add_argument("contract_name")
    parser.add_argument("function_name")
    parser.add_argument("--gate-text", required=True)
    parser.add_argument("--mutation-text", required=True)
    parser.add_argument("--gate-scope-modifier", default=None,
                         help="If the gate is enforced by a modifier rather than an "
                              "inline require(), the modifier's name (search its body "
                              "for --gate-text instead of the function's).")
    args = parser.parse_args()

    result = audit(args.sol_path, args.contract_name, args.function_name,
                    args.gate_text, args.mutation_text,
                    gate_scope_modifier=args.gate_scope_modifier)
    sys.exit(0 if result["all_dominate"] else 1)


if __name__ == "__main__":
    main()
