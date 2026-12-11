"""PoSP-inspired, post-commitment Tier 1 audits for the in-process FL runner."""

import hmac
import secrets
from collections import Counter
from dataclasses import replace
from time import perf_counter

from torch import Tensor

from fedverify.security.step_trace import DEFAULT_SAMPLE_K, StepTrace, TraceReport, sample_steps, verify_step_trace


class ProofOfSampling:
    """Allocate audit work using recent evidence about registered clients."""

    clean_rounds_required = 2
    reduced_proof_steps = 2

    def __init__(self, clients, *, expected_lr, full_audit_probability=0.25):
        if not 0 <= full_audit_probability <= 1:
            raise ValueError("full_audit_probability must be in [0, 1]")
        self._clients = {client.client_id: client for client in clients}
        self._streak = dict.fromkeys(self._clients, 0)
        self.expected_lr = expected_lr
        self.full_audit_probability = full_audit_probability
        self.last_round = None

    def start_round(self, round_num, updates):
        self._counts = Counter(u["client_id"] for u in updates)
        self._commitments = {
            u["client_id"]: (trace.commitment, trace.num_steps)
            for u in updates
            if isinstance(trace := u.get("zk_proof"), StepTrace) and isinstance(trace.grads, list)
        }
        # The coordinator draws entropy only after the round's submissions
        # are in. Publish it with the audit transcript after verification.
        self._nonce = secrets.token_bytes(32)
        self.last_round = {
            "round": round_num,
            "nonce": self._nonce.hex(),
            "clean_rounds_required": self.clean_rounds_required,
            "full_audit_probability": self.full_audit_probability,
            "full_proof_steps": DEFAULT_SAMPLE_K,
            "reduced_proof_steps": self.reduced_proof_steps,
            "clients": {},
        }

    def audit(self, update, global_model, initial_weights, max_batch_size):
        cid = update["client_id"]
        trace = update.get("zk_proof")
        commitment, num_steps = self._commitments.get(cid, (None, 0))
        client_row = {
            "commitment": commitment,
            "trace_steps": num_steps,
            "audit_mode": "none",
            "challenged_steps": [],
            "proofs_received": 0,
            "full_rank_matrices": 0,
            "prove_ms": 0.0,
            "verify_ms": 0.0,
        }
        self.last_round["clients"][cid] = client_row

        if cid not in self._clients or self._counts[cid] != 1:
            reason = "UNKNOWN_CLIENT_ID" if cid not in self._clients else "DUPLICATE_CLIENT_ID"
            return TraceReport(False, reason, num_steps)
        if not isinstance(trace, StepTrace):
            return TraceReport(False, "CHALLENGE_TRACE_REQUIRED")
        try:
            valid_commitment = isinstance(commitment, str) and len(commitment) == 64 and len(bytes.fromhex(commitment)) == 32
        except ValueError:
            valid_commitment = False
        if not valid_commitment or not num_steps:
            return TraceReport(False, "INVALID_TRACE_COMMITMENT", num_steps)

        expected_params = [name for name, p in global_model.model.named_parameters() if p.requires_grad]
        if (trace.param_names != expected_params or not isinstance(trace.shapes, dict)
                or trace.shapes.keys() != set(expected_params)):
            return TraceReport(False, "PARAM_SET_MISMATCH", num_steps)
        weights = update.get("weights")
        if not isinstance(weights, dict) or weights.keys() != initial_weights.keys() or any(
            not isinstance(weights[name], Tensor) or weights[name].shape != before.shape
            or (name in trace.shapes and weights[name].dtype != before.dtype)
            for name, before in initial_weights.items()
        ):
            return TraceReport(False, "UPDATE_SHAPE_OR_DTYPE_MISMATCH", num_steps)

        context = f"fedverify/posp/v1/{self.last_round['round']}/{cid}/{commitment}".encode()
        audit_draw = int.from_bytes(hmac.digest(self._nonce, b"audit/" + context, "sha256"), "big")
        established = self._streak[cid] >= self.clean_rounds_required
        random_full = established and audit_draw < int(self.full_audit_probability * (1 << 256))
        reduced = established and not random_full
        seed = hmac.digest(self._nonce, b"steps/" + context, "sha256").hex()
        budget = self.reduced_proof_steps if reduced else DEFAULT_SAMPLE_K
        steps = tuple(sample_steps(seed, num_steps, budget))
        client_row["audit_mode"] = "sampled" if reduced else "random_full" if random_full else "full"
        client_row["challenged_steps"] = list(steps)

        started = perf_counter()
        try:
            proofs = self._clients[cid].prove_trace_challenge(commitment, steps)
        except Exception:
            return TraceReport(False, "CHALLENGE_RESPONSE_UNAVAILABLE", num_steps)
        finally:
            client_row["prove_ms"] = (perf_counter() - started) * 1000
        if not isinstance(proofs, dict):
            return TraceReport(False, "INVALID_CHALLENGE_RESPONSE", num_steps)
        client_row["proofs_received"] = len(proofs)

        started = perf_counter()
        try:
            if trace.commitment != commitment or trace.num_steps != num_steps:
                return TraceReport(False, "COMMITMENT_MISMATCH", num_steps)
            submitted = replace(trace, sampled_steps=list(steps), proofs=proofs)
            report = verify_step_trace(
                submitted, initial_weights, weights, max_batch_size=max_batch_size,
                expected_lr=self.expected_lr, challenge_steps=steps, sample_rank_only=reduced,
            )
            client_row["full_rank_matrices"] = sum(
                1 for step in trace.grads for name in expected_params
                if len(trace.shapes[name]) == 2 and step.get(name) is not None
            )
            return report
        except (ArithmeticError, IndexError, KeyError, RuntimeError, TypeError, ValueError, AttributeError):
            return TraceReport(False, "MALFORMED_TRACE_OR_PROOF", num_steps)
        finally:
            client_row["verify_ms"] = (perf_counter() - started) * 1000

    def finish_round(self, reports, spectral_flags):
        flags = set(spectral_flags)
        for cid, row in self.last_round["clients"].items():
            report = reports[cid]
            status = "rejected" if not report["ok"] else "verified"
            if report["ok"] and cid in flags:
                status = "spectral_flag"
            elif report["ok"] and not report["proofs_checked"]:
                status = "limited_evidence"
            clean_rounds = 0
            if cid in self._streak:
                clean_rounds = self._streak[cid] + 1 if status == "verified" else 0
                self._streak[cid] = clean_rounds
            row.update(
                status=status, reason=report["reason"], clean_rounds=clean_rounds,
                eligible_for_reduced_audit=clean_rounds >= self.clean_rounds_required,
                rank_matrices_checked=report["rank_matrices_checked"],
                proofs_verified=report["proofs_checked"],
            )
        for cid in self._streak.keys() - reports.keys():
            self._streak[cid] = 0
