#!/usr/bin/env python3
"""
gate_dominance.py -- the corrected security check for Layer 3.

Replaces "does B1's opcode range overlap B2's opcode range" (nearly vacuous --
different functions almost always occupy different ranges) with the actual
invariant:

    Every path from function entry to the protected SSTORE must pass through
    the require()'s conditional jump. I.e. the require's basic block DOMINATES
    the SSTORE's basic block in the function's control-flow graph.

Scope/limitations (stated explicitly, not swept under the rug):
- Only resolves STATIC jump targets (dest pushed by a PUSH immediately
  preceding the JUMP/JUMPI, ignoring only DUP/SWAP in between). Solidity's
  internal control flow (require/if/for inside a single function) is almost
  always static. Dynamic dispatch (function selectors, JUMP tables) is NOT
  handled here and is out of scope for this analysis.
- Dominance is computed over the address range belonging to a single
  FunctionDefinition (identified via the same AST/srcmap containment logic
  as traceability.py), not the whole contract's dispatcher.
"""

from dataclasses import dataclass, field
from traceability import (
    decode_srcmap, build_pc_index, push_data_width,
    find_function_nodes, parse_src, walk_ast,
)

TERMINATORS = {0x00, 0xf3, 0xfd, 0xfe}  # STOP, RETURN, REVERT, INVALID
JUMP = 0x56
JUMPI = 0x57
JUMPDEST = 0x5b
DUP_RANGE = range(0x80, 0x90)
SWAP_RANGE = range(0x90, 0xa0)


@dataclass
class Instr:
    pc: int
    opcode: int
    push_val: int | None = None  # decoded immediate for PUSH ops


def disassemble(bytecode_hex: str) -> list[Instr]:
    code = bytes.fromhex(bytecode_hex[2:] if bytecode_hex.startswith("0x") else bytecode_hex)
    out = []
    pc = 0
    n = len(code)
    while pc < n:
        op = code[pc]
        width = push_data_width(op)
        val = None
        if width:
            val = int.from_bytes(code[pc + 1: pc + 1 + width], "big") if pc + 1 + width <= n else None
        out.append(Instr(pc, op, val))
        pc += 1 + width
    return out


@dataclass
class Block:
    start_pc: int
    instrs: list = field(default_factory=list)
    succs: set = field(default_factory=set)  # start_pc of successor blocks
    unresolved_dynamic_jump: bool = False

    @property
    def end_pc(self):
        return self.instrs[-1].pc


def build_blocks(instrs: list[Instr], lo: int, hi: int) -> dict[int, Block]:
    """Split instructions in [lo, hi] into basic blocks at JUMPDEST / post-jump points."""
    in_range = [i for i in instrs if lo <= i.pc <= hi]
    if not in_range:
        return {}

    leaders = {in_range[0].pc}
    for idx, ins in enumerate(in_range):
        if ins.opcode == JUMPDEST:
            leaders.add(ins.pc)
        if ins.opcode in (JUMP, JUMPI) and idx + 1 < len(in_range):
            leaders.add(in_range[idx + 1].pc)

    leaders_sorted = sorted(leaders)
    blocks: dict[int, Block] = {pc: Block(start_pc=pc) for pc in leaders_sorted}

    # assign instructions to blocks
    cur = None
    for ins in in_range:
        if ins.pc in blocks:
            cur = blocks[ins.pc]
        cur.instrs.append(ins)

    # wire up successor edges using global resolver
    for i, pc in enumerate(leaders_sorted):
        blk = blocks[pc]
        last = blk.instrs[-1]
        next_leader = leaders_sorted[i + 1] if i + 1 < len(leaders_sorted) else None

        if last.opcode in TERMINATORS:
            continue  # no successors
        elif last.opcode == JUMP:
            target = resolve_static_target_global(instrs, last.pc)
            if target is not None and target in blocks:
                blk.succs.add(target)
            else:
                blk.unresolved_dynamic_jump = True
        elif last.opcode == JUMPI:
            target = resolve_static_target_global(instrs, last.pc)
            if target is not None and target in blocks:
                blk.succs.add(target)
            else:
                blk.unresolved_dynamic_jump = True
            if next_leader is not None:
                blk.succs.add(next_leader)  # fallthrough (condition false)
        else:
            if next_leader is not None:
                blk.succs.add(next_leader)

    return blocks


def resolve_static_target_global(instrs: list[Instr], jump_pc: int) -> int | None:
    """Look backward from the JUMP/JUMPI for the nearest PUSH, skipping DUP/SWAP."""
    idx = next(i for i, ins in enumerate(instrs) if ins.pc == jump_pc)
    for ins in reversed(instrs[:idx]):
        if ins.push_val is not None:
            return ins.push_val
        if ins.opcode in DUP_RANGE or ins.opcode in SWAP_RANGE:
            continue
        break
    return None


def resolve_static_target(block_instrs: list[Instr]) -> int | None:
    """Legacy wrapper: unchanged behavior for blocks where the PUSH precedes the JUMP within the same block."""
    for ins in reversed(block_instrs[:-1]):
        if ins.push_val is not None:
            return ins.push_val
        if ins.opcode in DUP_RANGE or ins.opcode in SWAP_RANGE:
            continue
        break
    return None


def compute_dominators(blocks: dict[int, Block], entry_pc: int) -> dict[int, set[int]]:
    """Standard iterative forward-dominator computation."""
    all_pcs = set(blocks.keys())
    dom = {pc: set(all_pcs) for pc in all_pcs}
    dom[entry_pc] = {entry_pc}

    preds: dict[int, set[int]] = {pc: set() for pc in all_pcs}
    for pc, blk in blocks.items():
        for s in blk.succs:
            if s in preds:
                preds[s].add(pc)

    # Blocks the resolved CFG cannot reach from the entry (typically code
    # after an internal call, whose return is a dynamic JUMP this resolver
    # cannot follow) would otherwise keep the initial "every block dominates
    # me" set, so ANY gate -- even one placed after the write -- would be
    # reported as dominating them. Nothing is proven about such a block:
    # it is dominated by nothing (fail closed).
    reachable = {entry_pc}
    stack = [entry_pc]
    while stack:
        for s in blocks[stack.pop()].succs:
            if s in blocks and s not in reachable:
                reachable.add(s)
                stack.append(s)
    for pc in all_pcs - reachable:
        dom[pc] = set()

    changed = True
    while changed:
        changed = False
        for pc in all_pcs:
            if pc == entry_pc or pc not in reachable:
                continue
            p = preds[pc]
            if not p:
                continue
            new_dom = set.intersection(*(dom[pp] for pp in p)) | {pc}
            if new_dom != dom[pc]:
                dom[pc] = new_dom
                changed = True
    return dom


def block_containing(blocks: dict[int, Block], pc: int) -> int | None:
    for start, blk in blocks.items():
        if any(ins.pc == pc for ins in blk.instrs):
            return start
    return None


def check_gate_dominance(combined_json_path: str, contract_key: str,
                          function_name: str, gate_pc: int, mutation_pc: int):
    import json
    data = json.load(open(combined_json_path))
    contract_data = data["contracts"][contract_key]
    bytecode_hex = contract_data["bin-runtime"]
    srcmap_str = contract_data["srcmap-runtime"]

    file_name = contract_key.split(":")[0]
    ast_root = data["sources"][file_name]["AST"]

    srcmap_entries = decode_srcmap(srcmap_str)
    instr_to_pc, pc_to_instr = build_pc_index(bytecode_hex)
    instrs = disassemble(bytecode_hex)

    nodes = find_function_nodes(ast_root, {function_name})
    if not nodes:
        raise ValueError(f"function {function_name} not found")
    start, length, fidx = parse_src(nodes[0]["src"])
    from traceability import source_range_to_pc_set
    func_pcs = source_range_to_pc_set(start, length, fidx, srcmap_entries, instr_to_pc)
    if not func_pcs:
        raise ValueError(f"no bytecode resolved for {function_name}")

    lo, hi = min(func_pcs), max(func_pcs)
    blocks = build_blocks(instrs, lo, hi)
    entry_pc = min(blocks.keys())

    dom = compute_dominators(blocks, entry_pc)

    gate_block = block_containing(blocks, gate_pc)
    mutation_block = block_containing(blocks, mutation_pc)

    any_unresolved = any(b.unresolved_dynamic_jump for b in blocks.values())

    return {
        "function_range": (lo, hi),
        "num_blocks": len(blocks),
        "gate_block": gate_block,
        "mutation_block": mutation_block,
        "dominates": gate_block in dom.get(mutation_block, set()) if gate_block and mutation_block else False,
        "unresolved_dynamic_jumps": any_unresolved,
    }
