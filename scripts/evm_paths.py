#!/usr/bin/env python3
"""
evm_paths.py -- context-sensitive control flow for legacy-codegen EVM
bytecode, and the gate-protection check built on it.

Why this exists: gate_dominance.py resolves a JUMP only when a PUSH sits
right before it. Solidity returns from every internal call (helpers, ABI
encoders, internal functions such as verifyProof) with a JUMP whose target
was pushed by the CALLER, possibly hundreds of instructions earlier. Those
returns stay unresolved, the code after them has no predecessors, and a
naive dominator computation then reports any gate as dominating it -- even
a require() placed after the write. (scripts/traceability_caveats.py, case
C4, shows the old analysis passing exactly that.)

Here an abstract interpreter runs the bytecode from PC 0 tracking which
stack slots hold PUSHed constants through DUP/SWAP/POP. A state is
(block start, abstract stack); return addresses live on the stack, so each
calling context is its own state and internal calls are resolved precisely
(no infeasible caller-A-returns-to-caller-B paths).

Protection query, for a write (SSTORE) and a set of gate JUMPIs:
  the write is PROTECTED iff no path from PC 0 reaches it without passing a
  gate, where passing a gate means taking the non-reverting branch of a
  gate JUMPI whose other branch can only end in REVERT/INVALID.
Fail-closed: if the search meets an unresolved jump, or the write is not
reachable at all, it is reported UNKNOWN, never protected.
"""

from collections import deque
from dataclasses import dataclass, field

from gate_dominance import Instr, disassemble  # noqa: F401  (re-exported)

STOP, JUMP, JUMPI, JUMPDEST, PUSH0 = 0x00, 0x56, 0x57, 0x5B, 0x5F
SSTORE, RETURN, REVERT, INVALID, SELFDESTRUCT = 0x55, 0xF3, 0xFD, 0xFE, 0xFF
TERMINAL = {STOP: "stop", RETURN: "return", REVERT: "revert", INVALID: "revert", SELFDESTRUCT: "stop"}
MAX_STATES = 400_000


def _effects():
    e = {}
    for op in (0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0A, 0x0B, 0x10, 0x11, 0x12, 0x13, 0x14,
               0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C, 0x1D, 0x20):
        e[op] = (2, 1)
    e[0x08] = e[0x09] = (3, 1)
    e[0x15] = e[0x19] = (1, 1)
    for op in (0x30, 0x32, 0x33, 0x34, 0x36, 0x38, 0x3A, 0x3D, 0x41, 0x42, 0x43, 0x44, 0x45,
               0x46, 0x47, 0x48, 0x4A, 0x58, 0x59, 0x5A):
        e[op] = (0, 1)
    for op in (0x31, 0x35, 0x3B, 0x3F, 0x40, 0x49, 0x51, 0x54, 0x5C):
        e[op] = (1, 1)
    for op in (0x37, 0x39, 0x3E, 0x5E):
        e[op] = (3, 0)
    e[0x3C] = (4, 0)
    e[0x50] = (1, 0)
    e[0x52] = e[0x53] = e[0x55] = e[0x5D] = (2, 0)
    e[JUMPDEST] = (0, 0)
    for n in range(5):
        e[0xA0 + n] = (2 + n, 0)
    e[0xF0] = (3, 1)
    e[0xF1] = e[0xF2] = (7, 1)
    e[0xF4] = e[0xFA] = (6, 1)
    e[0xF5] = (4, 1)
    return e


EFFECTS = _effects()


@dataclass
class Graph:
    instrs: list
    block_of: dict                      # pc -> block start
    blocks: dict                        # block start -> [Instr]
    nodes: list = field(default_factory=list)       # (block, stack)
    succs: list = field(default_factory=list)       # node -> [node]
    end: list = field(default_factory=list)         # node -> terminal kind / "jump" / "unresolved"
    truncated: bool = False


def _split_blocks(instrs):
    blocks, block_of, cur = {}, {}, None
    prev = None
    for ins in instrs:
        if cur is None or ins.opcode == JUMPDEST or (prev is not None and (
                prev.opcode in (JUMP, JUMPI) or prev.opcode in TERMINAL or prev.opcode not in EFFECTS
                and not (0x60 <= prev.opcode <= 0x9F) and prev.opcode != PUSH0)):
            cur = ins.pc
            blocks[cur] = []
        blocks[cur].append(ins)
        block_of[ins.pc] = cur
        prev = ins
    return blocks, block_of


def _run_block(instrs, stack):
    """Execute one block abstractly. Returns (kind, targets, stack_after)."""
    st = list(stack)

    def pop():
        return st.pop() if st else None

    for ins in instrs:
        op = ins.opcode
        if 0x60 <= op <= 0x7F:
            st.append(ins.push_val)
        elif op == PUSH0:
            st.append(0)
        elif 0x80 <= op <= 0x8F:
            k = op - 0x7F
            st.append(st[-k] if len(st) >= k else None)
        elif 0x90 <= op <= 0x9F:
            k = op - 0x8F
            while len(st) < k + 1:
                st.insert(0, None)
            st[-1], st[-1 - k] = st[-1 - k], st[-1]
        elif op == JUMP:
            return "jump", [pop()], tuple(st)
        elif op == JUMPI:
            dest = pop()
            pop()
            return "jumpi", [dest], tuple(st)
        elif op in TERMINAL:
            return TERMINAL[op], [], tuple(st)
        elif op in EFFECTS:
            pops, pushes = EFFECTS[op]
            for _ in range(pops):
                pop()
            st.extend([None] * pushes)
        else:
            return "revert", [], tuple(st)  # undefined opcode == INVALID
        if len(st) > 1024:
            return "revert", [], tuple(st)
    return "fall", [], tuple(st)


def build_graph(bytecode_hex: str) -> Graph:
    instrs = disassemble(bytecode_hex)
    blocks, block_of = _split_blocks(instrs)
    starts = sorted(blocks)
    next_block = {s: starts[i + 1] if i + 1 < len(starts) else None for i, s in enumerate(starts)}
    g = Graph(instrs=instrs, block_of=block_of, blocks=blocks)
    index = {}

    def node(b, st):
        key = (b, st)
        if key not in index:
            index[key] = len(g.nodes)
            g.nodes.append(key)
            g.succs.append([])
            g.end.append(None)
            queue.append(index[key])
        return index[key]

    queue = deque()
    node(starts[0], ())
    while queue:
        if len(g.nodes) > MAX_STATES:
            g.truncated = True
            break
        n = queue.popleft()
        b, st = g.nodes[n]
        kind, targets, after = _run_block(blocks[b], st)
        out = []
        if kind in ("jump", "jumpi"):
            dest = targets[0]
            if dest is not None and dest in blocks and blocks[dest][0].opcode == JUMPDEST:
                out.append(node(dest, after))
                g.end[n] = "jump"
            else:
                g.end[n] = "unresolved"
            if kind == "jumpi" and next_block[b] is not None:
                out.append(node(next_block[b], after))
        elif kind == "fall":
            g.end[n] = "jump"
            if next_block[b] is not None:
                out.append(node(next_block[b], after))
        else:
            g.end[n] = kind
        g.succs[n] = out
    return g


def _revert_only(g: Graph):
    """Nodes from which every path ends in REVERT/INVALID (fixpoint)."""
    ok = [g.end[n] == "revert" for n in range(len(g.nodes))]
    changed = True
    while changed:
        changed = False
        for n in range(len(g.nodes)):
            if not ok[n] and g.end[n] == "jump" and g.succs[n] and all(ok[s] for s in g.succs[n]):
                ok[n] = True
                changed = True
    return ok


@dataclass
class Protection:
    status: str            # "PROTECTED" | "BYPASS" | "UNKNOWN"
    reason: str = ""


class GateChecker:
    """Build the graph once per contract, then query many (gate set, write) pairs."""

    def __init__(self, bytecode_hex: str):
        self.g = build_graph(bytecode_hex)
        self.revert_only = _revert_only(self.g)
        self.reachable_blocks = {self.g.nodes[n][0] for n in range(len(self.g.nodes))}

    def _is_gate_node(self, n, gate_jumpis):
        b, _ = self.g.nodes[n]
        last = self.g.blocks[b][-1]
        if last.opcode != JUMPI or last.pc not in gate_jumpis:
            return False
        succ = self.g.succs[n]
        return len(succ) == 2 and any(self.revert_only[s] for s in succ)

    def check(self, gate_jumpis, write_pc) -> Protection:
        g = self.g
        if g.truncated:
            return Protection("UNKNOWN", "state budget exhausted; control flow not fully explored")
        target_block = g.block_of.get(write_pc)
        if target_block not in self.reachable_blocks:
            return Protection("UNKNOWN", "write not reachable in the resolved control flow")
        gate_jumpis = set(gate_jumpis)
        seen = {0}
        queue = deque([0])
        while queue:
            n = queue.popleft()
            b, _ = g.nodes[n]
            if b == target_block:
                return Protection("BYPASS", f"a path reaches the write at pc {write_pc} without passing a gate")
            if g.end[n] == "unresolved":
                return Protection("UNKNOWN", f"unresolved jump at block {b} on a gate-free path")
            if self._is_gate_node(n, gate_jumpis):
                continue  # only the reverting branch leaves without the condition holding
            for s in g.succs[n]:
                if s not in seen:
                    seen.add(s)
                    queue.append(s)
        return Protection("PROTECTED")
