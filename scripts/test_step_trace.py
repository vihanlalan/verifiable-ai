#!/usr/bin/env python3
"""
test_step_trace.py -- end-to-end checks for per-step Tier 1
(fedverify/security/step_trace.py) on the real FEMNIST-shaped MLP
(784 -> 128 -> 128 -> 10, BatchNorm, dropout, SGD momentum 0.9, B = 64).

Covers:
  1. honest client                          -> accepted, per-step rank <= 64
  2. the OLD whole-round statement           -> accepts a full-rank forgery
                                               (demonstrates the vacuous bound)
  3. forgery, real trace + edited weights    -> REPLAY_MISMATCH
  4. forgery, trace rewritten to match       -> STEP_RANK_EXCEEDS_BATCH
  5. tampered gradient after commitment      -> COMMITMENT_MISMATCH
  6. client-chosen bound above server's      -> BATCH_BOUND_ABOVE_SERVER_LIMIT
  7. missing sampled Tensor-SumCheck proof   -> MISSING_SAMPLED_PROOF
  8. 50x + logit-shift attacker, real trace  -> REPLAY_MISMATCH
  9. same attacker, consistent forged trace  -> accepted (Tier 2's job)
 10. Adam optimizer replay                   -> accepted
 11. ZKVerificationFilter end-to-end         -> drops only the forger

Run from the project root:
    python scripts/test_step_trace.py
"""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parents[1]))

from fedverify.core.attackers import MaliciousClient, targeted_flip_factory  # noqa: E402
from fedverify.core.client import FederatedClient  # noqa: E402
from fedverify.models import MLPModel  # noqa: E402
from fedverify.security.step_trace import (  # noqa: E402
    TraceRecorder,
    build_trace,
    forge_trace_for_target,
    verify_step_trace,
)
from fedverify.security.tensor_sumcheck import TensorSumCheckProver, TensorSumCheckVerifier  # noqa: E402
from fedverify.security.zkp_prover import ZKVerificationFilter  # noqa: E402

B = 64
LR = 0.01
EPOCHS = 2
LAYER = "net.1.weight"  # 128 x 784, rank ceiling 128

failures = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}: {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        failures.append(name)


def make_loader(n=320, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, 28, 28, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=B, shuffle=True, drop_last=True, generator=g)


def fresh_model(seed=0):
    torch.manual_seed(seed)
    return MLPModel(input_dim=784, hidden_dim=128, output_dim=10, dropout=0.2)


def names_of(model):
    return [n for n, p in model.model.named_parameters() if p.requires_grad]


def np_state(state, names):
    return {n: state[n].detach().cpu().double().numpy() for n in names}


def with_full_rank_noise(state, scale=1e-2, seed=1):
    edited = {k: v.clone() for k, v in state.items()}
    rng = np.random.default_rng(seed)
    noise = torch.tensor(rng.standard_normal(tuple(edited[LAYER].shape)) * scale, dtype=edited[LAYER].dtype)
    edited[LAYER] = edited[LAYER] + noise
    return edited


def main():
    loader = make_loader()
    global_model = fresh_model()
    w0 = global_model.get_weights()

    # ------------------------------------------------------------------
    print("\n[1] Honest client")
    honest = FederatedClient(0, loader, global_model.clone(), enable_zkp=True)
    t0 = time.time()
    upd = honest.train(copy.deepcopy(w0), local_epochs=EPOCHS, lr=LR)
    trace = upd["zk_proof"]
    rep = verify_step_trace(trace, w0, upd["weights"], max_batch_size=B, expected_lr=LR)
    print(f"      {trace.num_steps} steps, {trace.nbytes() / 1e6:.1f} MB of gradients, "
          f"train+prove {time.time() - t0:.1f}s, proofs checked {rep.proofs_checked}")
    print(f"      max per-step rank {rep.max_rank_by_layer}  ceilings {rep.ceiling_by_layer}")
    print(f"      replay error {rep.replay_max_error:.2e} (tol {rep.replay_tolerance:.2e}); "
          f"vacuous {rep.vacuous_layers}; unverified buffers {len(rep.unverified_buffers)}")
    check("honest trace accepted", rep.ok, rep.reason)
    check("every 128-wide layer stays <= B", all(
        rep.max_rank_by_layer[n] <= B for n in rep.max_rank_by_layer if n not in rep.vacuous_layers))
    check("output layer (10x128) reported vacuous", rep.vacuous_layers == ["net.9.weight"], str(rep.vacuous_layers))
    check("sampled Tensor-SumCheck proofs were checked", rep.proofs_checked > 0)

    # ------------------------------------------------------------------
    print("\n[2] OLD whole-round statement on a full-rank forgery")
    forged_w = with_full_rank_noise(upd["weights"])
    wb = w0[LAYER].double().numpy()
    wa = forged_w[LAYER].double().numpy()
    n_samples = len(loader.dataset)
    old_bound = n_samples * EPOCHS
    old_proof = TensorSumCheckProver().prove(wb, wa, lr=LR, claimed_batch_size=old_bound)
    old_ok = TensorSumCheckVerifier().verify(old_proof, wb, wa, LR)
    print(f"      bound = {n_samples} samples x {EPOCHS} epochs = {old_bound} vs layer ceiling 128")
    check("old check ACCEPTS the forgery (the bug being fixed)", old_ok)

    # ------------------------------------------------------------------
    print("\n[3] Forgery: real trace, edited weights")
    rep = verify_step_trace(trace, w0, forged_w, max_batch_size=B, expected_lr=LR)
    check("rejected", not rep.ok and rep.reason == "REPLAY_MISMATCH", f"{rep.reason} on {rep.failing_layer}")

    # ------------------------------------------------------------------
    print("\n[4] Forgery: trace rewritten to replay to the edited weights")
    names = names_of(global_model)
    forged_grads = forge_trace_for_target(
        trace.optimizer, names, np_state(w0, names), trace.grads, np_state(forged_w, names),
    )
    forged_trace = build_trace(names, trace.shapes, trace.optimizer, B, forged_grads)
    rep = verify_step_trace(forged_trace, w0, forged_w, max_batch_size=B, expected_lr=LR)
    check("rejected by the per-step rank bound",
          not rep.ok and rep.reason == "STEP_RANK_EXCEEDS_BATCH",
          f"{rep.reason} at step {rep.failing_step}, {rep.failing_layer}")

    # ------------------------------------------------------------------
    print("\n[5] Gradient tampered after commitment")
    tampered = copy.copy(trace)
    tampered.grads = [dict(s) for s in trace.grads]
    tampered.grads[0][LAYER] = tampered.grads[0][LAYER].copy()
    tampered.grads[0][LAYER][0, 0] += 1e-3
    rep = verify_step_trace(tampered, w0, upd["weights"], max_batch_size=B, expected_lr=LR)
    check("rejected", rep.reason == "COMMITMENT_MISMATCH", rep.reason)

    # ------------------------------------------------------------------
    print("\n[6] Client declares a looser bound than the server allows")
    loose = build_trace(names, trace.shapes, trace.optimizer, 4096, trace.grads, sample_k=0)
    rep = verify_step_trace(loose, w0, upd["weights"], max_batch_size=B, expected_lr=LR)
    check("rejected", rep.reason == "BATCH_BOUND_ABOVE_SERVER_LIMIT", rep.reason)

    # ------------------------------------------------------------------
    print("\n[7] Sampled proof withheld")
    withheld = copy.copy(trace)
    withheld.proofs = dict(trace.proofs)
    withheld.proofs.pop(next(iter(withheld.proofs)))
    rep = verify_step_trace(withheld, w0, upd["weights"], max_batch_size=B, expected_lr=LR)
    check("rejected", rep.reason == "MISSING_SAMPLED_PROOF", rep.reason)

    # ------------------------------------------------------------------
    for forge, expect_ok, label in [(False, False, "[8] 50x + logit-shift attacker, real trace"),
                                    (True, True, "[9] same attacker, consistent forged trace")]:
        print(f"\n{label}")
        attacker = MaliciousClient(
            client_id=4, dataloader=loader, fed_model=global_model.clone(),
            flip_fn=targeted_flip_factory(3, 7), scale_factor=50.0, attack_start_round=1,
            source_label=3, target_label=7, enable_zkp=True, forge_consistent_trace=forge,
        )
        a_upd = attacker.train(copy.deepcopy(w0), local_epochs=EPOCHS, lr=LR, round_num=1)
        rep = verify_step_trace(a_upd["zk_proof"], w0, a_upd["weights"], max_batch_size=B, expected_lr=LR)
        if expect_ok:
            check("passes Tier 1 (semantic poisoning is Tier 2's job)", rep.ok,
                  f"{rep.reason}; max rank {rep.max_rank_by_layer}")
        else:
            check("rejected", rep.reason == "REPLAY_MISMATCH", f"{rep.reason} on {rep.failing_layer}")

    # ------------------------------------------------------------------
    print("\n[10] Adam optimizer")
    adam_model = fresh_model(seed=3)
    aw0 = adam_model.get_weights()
    net = adam_model.model
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    with TraceRecorder(net) as rec:
        net.train()
        for _ in range(EPOCHS):
            for x, y in loader:
                opt.zero_grad()
                adam_model.criterion(net(x), y).backward()
                opt.step()
    a_trace = rec.finalize(batch_bound=B, sample_k=2)
    rep = verify_step_trace(a_trace, aw0, adam_model.get_weights(), max_batch_size=B, expected_lr=1e-3)
    check("Adam trace accepted", rep.ok, f"{rep.reason}; replay err {rep.replay_max_error}")

    # ------------------------------------------------------------------
    print("\n[11] ZKVerificationFilter end-to-end")
    forger_upd = dict(upd, client_id=1, weights=forged_w, zk_proof=forged_trace)
    received = {}

    def capture(updates, gm):
        received["ids"] = [u["client_id"] for u in updates]
        return gm.get_weights()

    zk = ZKVerificationFilter(base_aggregation_fn=capture, verbose=False, max_batch_size=B)
    zk([upd, forger_upd], global_model)
    check("honest kept, forger dropped", received.get("ids") == [0] and zk.last_rejected_ids == [1],
          f"kept {received.get('ids')} rejected {zk.last_rejected_ids}")
    zk_nobound = ZKVerificationFilter(base_aggregation_fn=capture, verbose=False)
    zk_nobound([upd], global_model)
    check("fail-closed without a server batch bound", zk_nobound.last_rejected_ids == [0])

    print("\n" + "=" * 60)
    if failures:
        print(f"FAILED: {failures}")
        sys.exit(1)
    print("ALL STEP-TRACE TESTS PASSED")


if __name__ == "__main__":
    main()
