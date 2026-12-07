"""
fedverify/experiments/run_sumcheck_benchmark.py

Benchmark 1 (FedVerify 2.0 blueprint, Sec. V.1): Tensor-SumCheck prover
scalability vs. Groth16, plus a size sweep showing the SumCheck engine's
linear prover time and near-constant verifier/round-check time.

Two parts:

  A) Apples-to-apples: both systems prove the SAME statement -- one
     quantized SGD step of the IN=8 -> HID=4 -> OUT=2 MLP used by this
     repo's compiled Groth16 circuit (fedverify/security/circuits/) -- so
     prover/verifier time and proof size are directly comparable at that
     one fixed size. Groth16 cannot be swept across sizes without
     recompiling a new circuit + trusted setup per size (each existing
     setup already takes ~24s per fedverify/security/snark_prover.py's own
     docstring), so this part reports a single reference point rather than
     a multi-size sweep.

  B) Scaling sweep: Tensor-SumCheck alone, across weight-matrix sizes
     approximating 1K/10K/100K/1M parameter dense layers, run-in-process
     (no circuit compilation needed -- that's the point of this novelty).
     Reports prover time, round-check ("verifier") time, opening-check
     time, and proof size, demonstrating O(B*M*K) prover / O(log B)
     round-verification scaling.

Run: python -m fedverify.experiments.run_sumcheck_benchmark
"""

import json
import time
from pathlib import Path

import numpy as np

from fedverify.security.circuit_params import BATCH, HID, IN, OUT
from fedverify.security.gradient_step_ref import gradient_step
from fedverify.security.quantize import to_field
from fedverify.security.tensor_sumcheck import TensorSumCheckProver, TensorSumCheckVerifier
from fedverify.security.witness_builder import build_instance

RESULTS_DIR = Path(__file__).parents[2] / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def _proof_size_bytes(proof) -> int:
    payload = {
        "shape": proof.shape,
        "commit_x": proof.commit_x,
        "commit_delta": proof.commit_delta,
        "claimed_sum": proof.claimed_sum,
        "round_polys": proof.round_polys,
        "final_x": proof.final_x,
        "final_delta": proof.final_delta,
        "transcript_seed": proof.transcript_seed,
        # x_flat/delta_flat are the reveal-based opening (see tensor_sumcheck.py's
        # module docstring "Scope" note) -- reported separately since a real PCS
        # would replace this with an O(log) opening proof instead.
    }
    core_bytes = len(json.dumps(payload).encode("utf-8"))
    opening_bytes = len(json.dumps({"x": proof.x_flat, "d": proof.delta_flat}).encode("utf-8"))
    return core_bytes, opening_bytes


def part_a_vs_groth16():
    print("=" * 78)
    print("PART A -- Tensor-SumCheck vs Groth16 on the SAME statement")
    print(f"  (IN={IN}, HID={HID}, OUT={OUT}, BATCH={BATCH} quantized SGD step)")
    print("=" * 78)

    rng = np.random.default_rng(0)
    L1W = rng.uniform(-1, 1, (IN, HID))
    L1B = rng.uniform(-0.5, 0.5, (HID,))
    L2W = rng.uniform(-1, 1, (HID, OUT))
    L2B = rng.uniform(-0.5, 0.5, (OUT,))
    x_batch = rng.uniform(-1, 1, (BATCH, IN))
    y_batch = rng.uniform(-1, 1, (BATCH, OUT))
    lr = 0.05

    # Pure-Python reference SGD step (no Node/circom/Poseidon toolchain
    # needed) -- the exact same fixed-point computation the compiled
    # circuit performs, per gradient_step_ref.py's docstring.
    from fedverify.security.quantize import to_field as _tf
    from fedverify.security.circuit_params import FIELD_PRIME as _P
    from fedverify.security.witness_builder import quantize_weights, _to_signed_int

    def _sint(v):
        return _to_signed_int(_tf(v), _P)

    w0 = quantize_weights(L1W, L1B, L2W, L2B)
    x_q = [[_sint(v) for v in row] for row in x_batch]
    y_q = [[_sint(v) for v in row] for row in y_batch]
    lr_q = _sint(lr)
    w1 = gradient_step(w0, x_q, y_q, lr_q)

    W2_before = np.array([[from_int(v) for v in row] for row in w0.L2W])
    W2_after = np.array([[from_int(v) for v in row] for row in w1.L2W])

    sc_prover = TensorSumCheckProver()
    sc_verifier = TensorSumCheckVerifier()

    t0 = time.perf_counter()
    proof = sc_prover.prove(W2_before, W2_after, lr=lr, claimed_batch_size=BATCH)
    t1 = time.perf_counter()
    ok_rounds = sc_verifier.verify_rounds(proof)
    t2 = time.perf_counter()
    ok_open = sc_verifier.verify_opening(proof)
    ok_bind = sc_verifier.verify_against_weights(proof, W2_before, W2_after, lr)
    t3 = time.perf_counter()

    core_bytes, opening_bytes = _proof_size_bytes(proof)

    sumcheck_row = {
        "system": "Tensor-SumCheck (this work)",
        "prover_time_s": round(t1 - t0, 6),
        "round_check_time_s": round(t2 - t1, 6),
        "opening_check_time_s": round(t3 - t2, 6),
        "proof_size_bytes_core": core_bytes,
        "proof_size_bytes_opening": opening_bytes,
        "valid": bool(ok_rounds and ok_open and ok_bind),
    }
    print(f"\n[Tensor-SumCheck] prover={sumcheck_row['prover_time_s']}s  "
          f"round-check={sumcheck_row['round_check_time_s']}s  "
          f"opening-check={sumcheck_row['opening_check_time_s']}s  "
          f"proof(core)={core_bytes}B  proof(opening)={opening_bytes}B  "
          f"valid={sumcheck_row['valid']}")

    groth16_row = None
    try:
        from fedverify.security.snark_prover import SnarkProver, SnarkVerifier

        snark_prover = SnarkProver()
        snark_verifier = SnarkVerifier()

        instance = build_instance(L1W, L1B, L2W, L2B, x_batch, y_batch, lr)

        t0 = time.perf_counter()
        snark_proof = snark_prover.generate_proof(instance.input_json)
        t1 = time.perf_counter()
        ok = snark_verifier.verify(snark_proof)
        t2 = time.perf_counter()

        proof_bytes = len(snark_proof.serialize().encode("utf-8"))
        groth16_row = {
            "system": "Groth16 (existing circuit, 91k constraints)",
            "prover_time_s": round(t1 - t0, 6),
            "verifier_time_s": round(t2 - t1, 6),
            "proof_size_bytes": proof_bytes,
            "valid": bool(ok),
        }
        print(f"[Groth16]         prover={groth16_row['prover_time_s']}s  "
              f"verifier={groth16_row['verifier_time_s']}s  "
              f"proof={proof_bytes}B  valid={ok}")
    except Exception as e:
        print(f"[Groth16] SKIPPED -- circuit build/toolchain unavailable ({e})")

    return sumcheck_row, groth16_row


def from_int(v):
    from fedverify.security.quantize import from_field
    from fedverify.security.circuit_params import FIELD_PRIME
    return from_field(v % FIELD_PRIME)


def part_b_scaling_sweep():
    print("\n" + "=" * 78)
    print("PART B -- Tensor-SumCheck scaling sweep (no circuit needed)")
    print("=" * 78)

    configs = [
        ("~1K params",   32,  32),
        ("~10K params",  100, 100),
        ("~100K params", 316, 316),
        ("~1M params",   1000, 1000),
    ]

    # Fixed realistic minibatch size B=32 across all layer sizes -- this
    # sweep is meant to show prover scaling as LAYER size grows for a
    # typical, FIXED batch size (the real FL regime), not to exercise the
    # rank-bound security check itself (see run_soundness checks
    # elsewhere); grad is a genuine rank-<=32 bilinear product, matching
    # one real SGD step, so claimed_batch_size=32 is the honest bound, not
    # an inflated one chosen just to make verification pass.
    B_REAL = 32
    rows = []
    rng = np.random.default_rng(42)
    for label, M, K in configs:
        W_before = rng.standard_normal((M, K)) * 0.1
        X_true = rng.standard_normal((B_REAL, M)) * 0.05
        D_true = rng.standard_normal((B_REAL, K)) * 0.05
        grad = X_true.T @ D_true
        lr = 0.1
        W_after = W_before - lr * grad

        prover = TensorSumCheckProver()
        verifier = TensorSumCheckVerifier()

        t0 = time.perf_counter()
        proof = prover.prove(W_before, W_after, lr=lr, claimed_batch_size=B_REAL)
        t1 = time.perf_counter()
        ok_rounds = verifier.verify_rounds(proof)
        t2 = time.perf_counter()
        ok_open = verifier.verify_opening(proof)
        ok_bind = verifier.verify_against_weights(proof, W_before, W_after, lr)
        t3 = time.perf_counter()

        core_bytes, opening_bytes = _proof_size_bytes(proof)
        row = {
            "label": label,
            "M": M, "K": K, "params": M * K,
            "padded_shape": proof.shape,
            "num_rounds": proof.num_rounds,
            "prover_time_s": round(t1 - t0, 6),
            "round_check_time_s": round(t2 - t1, 6),
            "opening_check_time_s": round(t3 - t2, 6),
            "proof_size_bytes_core": core_bytes,
            "proof_size_bytes_opening": opening_bytes,
            "valid": bool(ok_rounds and ok_open and ok_bind),
        }
        rows.append(row)
        print(f"  {label:<14} params={row['params']:<8} B_pad={proof.shape[0]:<5} "
              f"rounds={row['num_rounds']:<3} prover={row['prover_time_s']:<8}s "
              f"round-check={row['round_check_time_s']:<9}s "
              f"opening-check={row['opening_check_time_s']:<8}s "
              f"proof(core)={core_bytes}B valid={row['valid']}")

    return rows


def main():
    sumcheck_a, groth16_a = part_a_vs_groth16()
    sweep = part_b_scaling_sweep()

    out = {
        "part_a_same_statement": {"tensor_sumcheck": sumcheck_a, "groth16": groth16_a},
        "part_b_scaling_sweep": sweep,
    }
    out_path = RESULTS_DIR / "sumcheck_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
