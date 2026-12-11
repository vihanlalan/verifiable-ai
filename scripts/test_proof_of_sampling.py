from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from backend.routers import pipeline
from fedverify.security.proof_of_sampling import ProofOfSampling
from fedverify.security.step_trace import build_trace, prove_trace_steps, replay
from fedverify.security.zkp_prover import ZKVerificationFilter


LR = 0.01


def make_filter(full_audit_probability=0):
    module = torch.nn.Linear(4, 4, bias=False)
    model = SimpleNamespace(model=module, get_weights=module.state_dict)
    client = SimpleNamespace(client_id=0)
    sampling = ProofOfSampling([client], expected_lr=LR, full_audit_probability=full_audit_probability)
    verifier = ZKVerificationFilter(max_batch_size=1, verbose=False, sampling=sampling)
    return model, client, sampling, verifier


def make_update(model, client, invalid_step=None):
    weight = np.ones((4, 4), dtype=np.float32)
    grads = [{"weight": weight.copy()} for _ in range(8)]
    if invalid_step is not None:
        grads[invalid_step]["weight"] = np.eye(4, dtype=np.float32)
    optimizer = {"type": "SGD", "lr": LR, "momentum": 0, "nesterov": False,
                 "dampening": 0, "weight_decay": 0, "maximize": False}
    initial = model.get_weights()["weight"].numpy()
    trace = build_trace(["weight"], {"weight": (4, 4)}, optimizer, 1, grads, sample_k=0)
    replayed, _ = replay(optimizer, {"weight": initial}, grads, ["weight"])
    response = lambda commitment, steps: prove_trace_steps(trace, steps)
    client.prove_trace_challenge = response
    return {"client_id": 0, "zk_proof": trace, "weights": {"weight": torch.tensor(replayed["weight"]).float()},
            "lr": LR, "num_samples": 8}


@pytest.mark.parametrize("full_probability,mode,rank_checks,proofs", [(0, "sampled", 8, 2), (1, "random_full", 8, 4)])
def test_evidence_changes_work_after_two_clean_rounds(full_probability, mode, rank_checks, proofs):
    model, client, sampling, verifier = make_filter(full_probability)
    for count in range(1, 4):
        update = make_update(model, client)
        assert not update["zk_proof"].proofs
        assert torch.equal(verifier([update], model)["weight"], update["weights"]["weight"])
        row = sampling.last_round["clients"][0]
        assert row["clean_rounds"] == count
    assert (row["audit_mode"], row["rank_matrices_checked"], row["proofs_verified"]) == (mode, rank_checks, proofs)
    assert row["full_rank_matrices"] == 8


@pytest.mark.parametrize("fault,reason", [("missing", "MISSING_SAMPLED_PROOF"),
                                          ("mutated", "COMMITMENT_MISMATCH"),
                                          ("edited_weights", "REPLAY_MISMATCH"),
                                          ("non_finite", "NON_FINITE_GRADIENT"),
                                          ("rank", "STEP_RANK_EXCEEDS_BATCH")])
def test_fault_rejects_update_preserves_model_and_resets_streak(fault, reason):
    model, client, sampling, verifier = make_filter(full_audit_probability=1)
    for _ in range(2):
        verifier([make_update(model, client)], model)
    update = make_update(model, client, invalid_step=0 if fault == "rank" else None)
    trace = update["zk_proof"]
    if fault == "missing":
        client.prove_trace_challenge = lambda *_: {}
    elif fault == "mutated":
        trace.grads[0]["weight"][0, 0] += 1
    elif fault == "edited_weights":
        update["weights"]["weight"] += 1
    elif fault == "non_finite":
        trace.grads[0]["weight"][0, 0] = np.nan
        client.prove_trace_challenge = lambda *_: {}

    assert torch.equal(verifier([update], model)["weight"], model.get_weights()["weight"])
    row = sampling.last_round["clients"][0]
    assert row["status"] == "rejected"
    assert row["reason"] == reason
    assert row["clean_rounds"] == 0
    verifier([make_update(model, client)], model)
    assert sampling.last_round["clients"][0]["audit_mode"] == "full"


def test_reduced_audit_still_rank_checks_unsampled_steps(monkeypatch):
    model, client, sampling, verifier = make_filter()
    for _ in range(2):
        verifier([make_update(model, client)], model)
    monkeypatch.setattr("fedverify.security.proof_of_sampling.sample_steps", lambda *_: [0, 1])

    # The violation sits outside the two proof steps; the rank scan covers
    # every step regardless, so a reduced audit still rejects it.
    verifier([make_update(model, client, invalid_step=7)], model)
    row = sampling.last_round["clients"][0]
    assert row["audit_mode"] == "sampled"
    assert row["reason"] == "STEP_RANK_EXCEEDS_BATCH"


def test_spectral_flag_removes_reduced_audit_eligibility():
    model, client, sampling, verifier = make_filter()
    for _ in range(2):
        verifier([make_update(model, client)], model)
    assert sampling.last_round["clients"][0]["eligible_for_reduced_audit"]

    verifier.base_fn = lambda _updates, global_model: global_model.get_weights()
    verifier.base_fn.last_flagged_ids = [0]
    verifier([make_update(model, client)], model)
    row = sampling.last_round["clients"][0]
    assert row["status"] == "spectral_flag"
    assert row["clean_rounds"] == 0


def test_simulated_update_can_promote_buffer_dtype():
    model, client, sampling, verifier = make_filter()
    model.model.register_buffer("batches", torch.tensor(0, dtype=torch.long))
    update = make_update(model, client)
    update["weights"]["batches"] = torch.tensor(1.0)

    verifier([update], model)
    assert sampling.last_round["clients"][0]["status"] == "verified"

    update["weights"]["weight"] = update["weights"]["weight"].double()
    verifier([update], model)
    assert sampling.last_round["clients"][0]["reason"] == "UPDATE_SHAPE_OR_DTYPE_MISMATCH"


def test_live_pipeline_wires_client_proofs_spectral_and_lineage(monkeypatch, tmp_path):
    generator = torch.Generator().manual_seed(42)
    images = torch.rand(24, 1, 28, 28, generator=generator)
    labels = torch.arange(24) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    monkeypatch.setattr(pipeline, "load_data", lambda: ([loader] * 5, loader))
    monkeypatch.setattr(pipeline, "run_traceability_audit", lambda **_: ([], {"is_valid": True}))
    monkeypatch.setattr(pipeline, "PIPELINE_DIR", tmp_path)
    monkeypatch.setitem(pipeline.CONFIG, "hidden_dim", 8)
    monkeypatch.setitem(pipeline.CONFIG, "batch_size", 4)
    monkeypatch.setitem(pipeline.CONFIG, "attack_start_round", 3)

    def run_synchronously(kind, target):
        job = pipeline.Job("local-test", kind)
        job.result = target(job)
        job.status = "done"
        monkeypatch.setattr(pipeline.jobs, "get", lambda job_id: job)
        return job.id

    monkeypatch.setattr(pipeline.jobs, "start", run_synchronously)
    request = pipeline.PipelineRunRequest(global_rounds=3, local_epochs=1, proof_of_sampling=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reply = pipeline.get_job(pipeline.run_pipeline(request)["job_id"])
    assert reply["status"] == "done"
    rounds = [row for row in reply["rows"] if row["stage"] == "round"]
    assert len(rounds) == len(reply["result"]["lineage"]) == 3
    assert all(row["tier2_certificate_sha256"] for row in rounds)
    assert all(row["proof_of_sampling"]["clients"][0]["proofs_verified"] > 0 for row in rounds)
    assert rounds[-1]["attack_active"]
    assert (tmp_path / "local-test" / "proof_of_sampling.json").is_file()
