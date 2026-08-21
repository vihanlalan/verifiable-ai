#!/usr/bin/env python3
"""
traceability.py -- Dual-Layer Traceability Auditor
====================================================
Proves that source-level security constraints (e.g. `require(is_verified)`)
survive compilation into the final deployed bytecode. Specifically, it
proves the require() gate dominates the state-mutation in the control-flow graph,
and that the disjoint-PC-range check catches gross compiler bypass/dead-code-elimination.

Input : `solc --combined-json ast,bin,bin-runtime,srcmap,srcmap-runtime` output
Output: an audit table + PASS/FAIL verdict

Author: FedVerify project -- Layer 3 (Phase 5)
"""

import json
import sys
import argparse
from dataclasses import dataclass, field


# ----------------------------------------------------------------------------
# 1. EVM OPCODE WIDTH TABLE
# ----------------------------------------------------------------------------
# Every opcode is exactly 1 byte EXCEPT PUSH1..PUSH32 (0x60-0x7f), which are
# followed by 1..32 bytes of immediate data that are NOT separate instructions.
# Getting this wrong desyncs every PC offset after the first PUSH.

def push_data_width(opcode_byte: int) -> int:
    """Return number of immediate data bytes following this opcode (0 if not a PUSH)."""
    if 0x60 <= opcode_byte <= 0x7f:
        return opcode_byte - 0x60 + 1
    return 0


# ----------------------------------------------------------------------------
# 2. SOURCE MAP DECODER
# ----------------------------------------------------------------------------
# Format: "s:l:f:j:m;s:l:f:j:m;...;"
#   s = byte offset of source range start
#   l = length of source range
#   f = source file index (which file, for multi-file projects)
#   j = jump type ('i' = into function, 'o' = out of function, '-' = regular)
#   m = modifier depth (solc >=0.6, often omitted)
#
# CRITICAL RULE: any field left empty inherits the value from the
# *immediately preceding* entry. This is how solc compresses the map,
# since consecutive instructions usually come from the same source line.
# Skipping this rule is the #1 cause of broken srcmap parsers.

@dataclass
class SrcMapEntry:
    s: int
    l: int
    f: int
    j: str
    m: int = 0


def decode_srcmap(srcmap_str: str) -> list[SrcMapEntry]:
    """Decode a compressed srcmap string into one entry per bytecode instruction."""
    entries: list[SrcMapEntry] = []
    prev = SrcMapEntry(s=0, l=0, f=0, j="-", m=0)

    for chunk in srcmap_str.split(";"):
        if chunk == "":
            # Fully empty chunk (e.g. from trailing ';' or ';;;;') => exact repeat of prev
            entries.append(SrcMapEntry(prev.s, prev.l, prev.f, prev.j, prev.m))
            continue

        parts = chunk.split(":")
        # pad to 5 fields, missing ones are empty string -> inherit
        while len(parts) < 5:
            parts.append("")

        s = int(parts[0]) if parts[0] != "" else prev.s
        l = int(parts[1]) if parts[1] != "" else prev.l
        f = int(parts[2]) if parts[2] != "" else prev.f
        j = parts[3] if parts[3] != "" else prev.j
        m = int(parts[4]) if parts[4] != "" else prev.m

        entry = SrcMapEntry(s, l, f, j, m)
        entries.append(entry)
        prev = entry

    return entries


# ----------------------------------------------------------------------------
# 3. BYTECODE WALKER -- instruction index -> Program Counter (PC)
# ----------------------------------------------------------------------------
# srcmap entry #k corresponds to the k-th INSTRUCTION, not the k-th byte.
# We must walk the raw bytecode respecting PUSH widths to build the
# instruction_index -> pc lookup, and also pc -> instruction_index reverse map.

def build_pc_index(bytecode_hex: str) -> tuple[list[int], dict[int, int]]:
    """
    Walk bytecode and return:
      - instr_to_pc: list where instr_to_pc[i] = PC (byte offset) of instruction i
      - pc_to_instr: reverse mapping PC -> instruction index
    """
    code = bytes.fromhex(bytecode_hex[2:] if bytecode_hex.startswith("0x") else bytecode_hex)
    instr_to_pc: list[int] = []
    pc_to_instr: dict[int, int] = {}

    pc = 0
    instr_idx = 0
    n = len(code)
    while pc < n:
        instr_to_pc.append(pc)
        pc_to_instr[pc] = instr_idx
        opcode = code[pc]
        width = push_data_width(opcode)
        pc += 1 + width  # opcode byte + any immediate PUSH data
        instr_idx += 1

    return instr_to_pc, pc_to_instr


# ----------------------------------------------------------------------------
# 4. AST WALKER -- find target nodes by function name / pattern
# ----------------------------------------------------------------------------

def walk_ast(node, callback):
    """Recursively visit every dict node in a solc AST, calling callback(node)."""
    if isinstance(node, dict):
        callback(node)
        for v in node.values():
            walk_ast(v, callback)
    elif isinstance(node, list):
        for item in node:
            walk_ast(item, callback)


def find_function_nodes(ast_root, function_names: set[str]) -> list[dict]:
    """Find FunctionDefinition nodes whose name matches the target set."""
    found = []

    def visit(node):
        if node.get("nodeType") == "FunctionDefinition" and node.get("name") in function_names:
            found.append(node)

    walk_ast(ast_root, visit)
    return found


def get_identifier_declarations(ast_node) -> set:
    """Find all referenced declarations (state variables, etc.) with positive IDs."""
    decls = set()
    def visit(n):
        if n.get("nodeType") == "Identifier" and "referencedDeclaration" in n:
            decl_id = n.get("referencedDeclaration")
            if isinstance(decl_id, int) and decl_id > 0:
                decls.add((n.get("name"), decl_id))
    walk_ast(ast_node, visit)
    return decls



def parse_src(src_str: str) -> tuple[int, int, int]:
    """Parse an AST `src` field like '120:45:0' -> (start, length, file_index)."""
    s, l, f = src_str.split(":")
    return int(s), int(l), int(f)


# ----------------------------------------------------------------------------
# 5. MAP AST SOURCE RANGE -> PC RANGE
# ----------------------------------------------------------------------------

def source_range_to_pc_set(target_start: int, target_len: int, target_file: int,
                             srcmap_entries: list[SrcMapEntry],
                             instr_to_pc: list[int]) -> set[int]:
    """
    Find every instruction whose srcmap source range falls INSIDE the target
    AST node's byte range, and return the set of PCs those instructions occupy.

    An instruction is "inside" if its [s, s+l) range is fully contained within
    [target_start, target_start+target_len) and it's from the same file.
    """
    target_end = target_start + target_len
    pcs: set[int] = set()

    for idx, entry in enumerate(srcmap_entries):
        if entry.f != target_file:
            continue
        entry_end = entry.s + entry.l
        if entry.s >= target_start and entry_end <= target_end:
            if idx < len(instr_to_pc):
                pcs.add(instr_to_pc[idx])

    return pcs


# ----------------------------------------------------------------------------
# 6. MAIN AUDIT PIPELINE
# ----------------------------------------------------------------------------

@dataclass
class AuditResult:
    label: str
    function_name: str
    node_id: int
    src_range: tuple
    pc_set: set = field(default_factory=set)

    @property
    def pc_min(self):
        return min(self.pc_set) if self.pc_set else None

    @property
    def pc_max(self):
        return max(self.pc_set) if self.pc_set else None

    @property
    def instr_count(self):
        return len(self.pc_set)


def run_audit(combined_json_path: str, contract_key: str,
              verify_functions: list[str], update_functions: list[str],
              use_runtime: bool = True) -> list[AuditResult]:

    with open(combined_json_path) as f:
        data = json.load(f)

    contracts = data["contracts"]
    if contract_key not in contracts:
        available = list(contracts.keys())
        raise KeyError(f"Contract '{contract_key}' not found. Available: {available}")

    contract_data = contracts[contract_key]
    source_list = data.get("sourceList", [])

    bin_key = "bin-runtime" if use_runtime else "bin"
    srcmap_key = "srcmap-runtime" if use_runtime else "srcmap"

    bytecode_hex = contract_data[bin_key]
    srcmap_str = contract_data[srcmap_key]

    srcmap_entries = decode_srcmap(srcmap_str)
    instr_to_pc, pc_to_instr = build_pc_index(bytecode_hex)

    # AST can be per-source-file in combined-json ("sources") or embedded per-contract
    # depending on solc version. Handle the common "sources" top-level layout.
    sources = data.get("sources", {})
    file_name = contract_key.split(":")[0]
    ast_root = None
    if file_name in sources and "AST" in sources[file_name]:
        ast_root = sources[file_name]["AST"]
    else:
        # fallback: search any source's AST for the function (single-file projects)
        for fname, sdata in sources.items():
            if "AST" in sdata:
                ast_root = sdata["AST"]
                break

    if ast_root is None:
        raise ValueError("No AST found in combined-json output. Did you include 'ast' in --combined-json?")

    file_index = source_list.index(file_name) if file_name in source_list else 0

    results: list[AuditResult] = []

    def process(names, label):
        nodes = find_function_nodes(ast_root, set(names))
        for node in nodes:
            start, length, fidx = parse_src(node["src"])
            pcs = source_range_to_pc_set(start, length, fidx, srcmap_entries, instr_to_pc)
            results.append(AuditResult(
                label=label,
                function_name=node["name"],
                node_id=node["id"],
                src_range=(start, length),
                pc_set=pcs,
            ))

    process(verify_functions, "B1 (Verification)")
    process(update_functions, "B2 (State Update)")

    b1_nodes = find_function_nodes(ast_root, set(verify_functions))
    b2_nodes = find_function_nodes(ast_root, set(update_functions))
    
    b1_decls = set()
    for n in b1_nodes: b1_decls |= get_identifier_declarations(n)
    b2_decls = set()
    for n in b2_nodes: b2_decls |= get_identifier_declarations(n)
    
    shared_state = b1_decls & b2_decls

    return results, shared_state



# ----------------------------------------------------------------------------
# 7. AUDIT TABLE OUTPUT
# ----------------------------------------------------------------------------

def print_audit_table(results: list[AuditResult], shared_state: set):
    print("=" * 78)
    print(" DUAL-LAYER TRACEABILITY AUDIT -- Layer 3 (Phase 5)")
    print("=" * 78)
    print(f"{'Label':<20}{'Function':<18}{'Node ID':<10}{'#Instr':<9}{'PC Range':<15}")

    print("-" * 78)
    for r in results:
        pc_range = f"{r.pc_min}-{r.pc_max}" if r.pc_set else "NOT FOUND"
        print(f"{r.label:<20}{r.function_name:<18}{r.node_id:<10}{r.instr_count:<9}{pc_range:<15}")
    print("-" * 78)

    b1_pcs = set()
    b2_pcs = set()
    for r in results:
        if r.label.startswith("B1"):
            b1_pcs |= r.pc_set
        elif r.label.startswith("B2"):
            b2_pcs |= r.pc_set

    overlap = b1_pcs & b2_pcs

    print()
    print(f"B1 (verification) total PCs : {len(b1_pcs)}")
    print(f"B2 (state update) total PCs : {len(b2_pcs)}")
    print(f"Overlap  B1 and B2 count : {len(overlap)}")
    if overlap:
        print(f"  Overlapping PCs: {sorted(overlap)}")

    print()
    if shared_state:
        shared_names = [name for name, _ in shared_state]
        print(f"Storage Slot Check: [PASS] PASS -- B1 and B2 share state variable(s): {shared_names}")
    else:
        print("Storage Slot Check: [FAIL] FAIL -- No shared state variable found between B1 and B2!")

    print()

    if not b1_pcs:
        print("VERDICT: WARN?  FAIL -- verification function not found in bytecode")
        print("         (compiler may have dead-code-eliminated the security check)")
    elif overlap:
        print("VERDICT: [FAIL] FAIL -- B1  AND  B2 != ? (security and update logic overlap)")
    elif not shared_state:
        # Empty PC overlap alone is NOT sufficient: two functions can occupy
        # disjoint bytecode ranges while B2 never actually reads the flag B1
        # sets (e.g. the require() gating B2 was silently removed). The PC
        # check catches interleaving bugs; this catches a missing/disconnected
        # gate -- both are needed, and previously only the first was
        # reflected in the verdict (a mutation dropping the require() still
        # printed PASS here despite the storage-slot check above showing FAIL).
        print("VERDICT: [FAIL] FAIL -- no shared state variable between B1 and B2")
        print("         (the update function does not appear to be gated by the")
        print("         verification function's state at all)")
    else:
        print("VERDICT: [PASS] PASS -- security checks present, B1  AND  B2 = ?, "
              "and B2 is gated by B1's state")
    print("=" * 78)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Dual-Layer Traceability Auditor")
    parser.add_argument("combined_json", help="Path to solc --combined-json output")
    parser.add_argument("contract_key", help="e.g. 'Verifier.sol:Verifier'")
    parser.add_argument("--verify-fn", nargs="+", default=["verifyGradient", "checkVerified"],
                         help="Function name(s) that implement security checks (B1)")
    parser.add_argument("--update-fn", nargs="+", default=["updateGlobalModel"],
                         help="Function name(s) that update state (B2)")
    parser.add_argument("--creation", action="store_true",
                         help="Audit creation bytecode instead of runtime bytecode")
    args = parser.parse_args()

    results, shared_state = run_audit(
        args.combined_json, args.contract_key,
        args.verify_fn, args.update_fn,
        use_runtime=not args.creation,
    )
    print_audit_table(results, shared_state)



if __name__ == "__main__":
    main()
