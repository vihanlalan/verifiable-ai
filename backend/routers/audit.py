"""Runs the real Solidity gate-dominance mutation tests on demand and
reports pass/fail -- the same checks scripts/mutation_test_judge.py
performs offline, wrapped so the frontend can trigger and display them."""

import io
import contextlib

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
        "targets": [
            "submitUpdate (inline require)",
            "commitModel (onlyAggregator modifier)",
            "slashClient (onlyAggregator modifier)",
        ],
    }
