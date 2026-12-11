import pytest

pytest.importorskip("web3")
pytest.importorskip("eth_tester")

from backend.routers.chain import SampledGroth16Request, sampled_groth16
from fedverify.security.snark_prover import SnarkProver


def test_unsampled_commitment_resolves_without_proving(monkeypatch):
    def unexpected_proving(*_):
        pytest.fail("An unselected submission attempted to generate a proof")

    monkeypatch.setattr(SnarkProver, "generate_proof", unexpected_proving)
    result = sampled_groth16(SampledGroth16Request(probability_bps=0))
    assert result["outcome"] == "not_selected"
    assert result["commitment"]["resolved"]
    assert not result["commitment"]["selected"]
    assert result["replay_rejected"]
    assert result["proof_time_s"] is None
    assert result["response_gas"] is None


def test_selected_commitment_resolves_with_real_groth16_proof():
    prover = SnarkProver()
    if not all(path.is_file() for path in (prover.wasm_path, prover.witness_gen_js, prover.zkey_path)):
        pytest.skip("Compile the GradientStep circuit and prepare its Groth16 proving key first")

    result = sampled_groth16(SampledGroth16Request(probability_bps=10000))
    assert result["outcome"] == "proof_verified"
    assert result["commitment"]["selected"]
    assert result["commitment"]["resolved"]
    assert result["proof_time_s"] > 0
    assert result["response_gas"] > 0
    assert result["replay_rejected"]
