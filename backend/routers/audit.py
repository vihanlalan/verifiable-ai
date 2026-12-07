"""Runs the real Solidity gate-dominance mutation tests on demand and
reports pass/fail -- the same checks scripts/mutation_test_judge.py
performs offline, wrapped so the frontend can trigger and display them."""

import contextlib
import io
import re

from fastapi import APIRouter

router = APIRouter(prefix="/api/audit", tags=["audit"])


@router.post("/run-mutation-tests")
def run_mutation_tests():
    import scripts.mutation_test_judge as mtj

    buf = io.StringIO()
    passed = True
    try:
        with contextlib.redirect_stdout(buf):
            mtj.main()
    except SystemExit as exc:
        passed = exc.code in (None, 0)
    except AssertionError:
        passed = False

    output = buf.getvalue()
    return {
        "passed": "ALL MUTATION TESTS PASSED" in output,
        "output": output,
        "cells": _parse_cells(output),
        "targets": [
            "submitUpdate (inline require)",
            "commitModel (onlyAggregator modifier)",
            "slashClient (onlyAggregator modifier)",
        ],
    }


def _parse_cells(output: str):
    """One row per (function, optimizer) block of mutation_test_judge's log:
    did the honest contract pass, and was the gate-stripped mutant caught?"""
    cells = []
    blocks = re.split(r"^=+\s*$", output, flags=re.MULTILINE)
    for i, block in enumerate(blocks):
        m = re.match(r"\s*(\w+) \(([^)]*)\)\s+\[optimizer=(ON|OFF)\]\s*$", block)
        if not m or i + 1 >= len(blocks):
            continue
        body = blocks[i + 1]
        cells.append({
            "function": m.group(1),
            "gate": m.group(2),
            "optimizer": m.group(3),
            "honest_pass": "PASS: honest" in body,
            "mutant_caught": "PASS: mutant" in body,
        })
    return cells
