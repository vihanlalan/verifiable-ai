# FedVerify Phase A — GradientStep circuit

Proves one quantized SGD step of an `8 -> 4 (ReLU) -> 2` MLP over a
batch of 4 samples, binding the client's local batch and pre/post-training
weights to Poseidon commitments (see `gradient_step.circom` header for the
full statement).

## Toolchain

- `circom` 2.2.3 — compiler (binary vendored at `tools/circom.exe`, not on
  PATH; downloaded from the [iden3/circom releases](https://github.com/iden3/circom/releases))
- `snarkjs` 0.7.x, `circomlib` 2.0.5, `circomlibjs` 0.1.7 — installed via
  the repo-root `package.json`
- Proving system: **Groth16**, not PLONK. Both were implemented and
  benchmarked against this circuit's real 91,074 constraints:
  `snarkjs plonk setup` scales badly super-linearly for a circuit this
  size (a 20k-constraint sub-benchmark alone took over an hour of CPU
  time vs. 2.7s for 2k constraints; the full circuit did not finish in
  3+ hours). `snarkjs groth16 setup` on the identical r1cs/ptau finished
  in 23.6s. This is a performance issue in snarkjs's PLONK implementation
  for circuits this size, not a property of the circuit or hardware.
  Groth16 was substituted for practicality — everything else (circuit,
  Poseidon commitments, witness building, Python prover/verifier
  interface) is unchanged. The only real trade-off: Groth16's zkey is
  circuit-specific (one trusted-setup ceremony per circuit version)
  rather than PLONK's fully universal/updatable setup — a non-issue for
  a research prototype.

## One-time setup (already run; artifacts live in `build/`, gitignored)

```bash
# 1. Compile the circuit
../../../tools/circom.exe main.circom --r1cs --wasm --sym -o build

# 2. Powers of Tau (universal, reusable across circuits up to 2^17 constraints)
cd build
npx snarkjs powersoftau new bn128 17 pot17_0000.ptau -v
npx snarkjs powersoftau contribute pot17_0000.ptau pot17_0001.ptau \
    --name="FedVerify prototype contribution" -v -e="<entropy>"
npx snarkjs powersoftau prepare phase2 pot17_0001.ptau pot17_final.ptau -v

# 3. Circuit-specific Groth16 setup and a local research contribution
npx snarkjs groth16 setup main.r1cs pot17_final.ptau main_initial.zkey
npx snarkjs zkey contribute main_initial.zkey main_groth16.zkey \
    --name="FedVerify prototype Phase 2 contribution" -e="<fresh entropy>"

# 4. Export the verification key (Python/JS proof verification)
npx snarkjs zkey export verificationkey main_groth16.zkey verification_key.json

# 5. Export a Solidity verifier (copied to fedverify/contracts/GradientStepVerifier.sol)
npx snarkjs zkey export solidityverifier main_groth16.zkey Groth16Verifier.sol
```

> The Powers-of-Tau contribution here uses a single, non-adversarial
> contribution and is **not** a production-grade trusted setup — fine for
> a research prototype, but do not reuse `pot17_final.ptau` for anything
> where the toxic waste matters. Groth16's own circuit-specific setup
> (`main_groth16.zkey`) inherits this same caveat and, unlike PLONK,
> cannot be made universal/reusable across circuit versions — regenerate
> it (step 3) whenever `gradient_step.circom` changes. A production
> deployment should either reuse a well-known public Powers-of-Tau
> ceremony (e.g. the Hermez/iden3 `powersOfTau28` transcript) or run a
> real multi-party ceremony for both phases.

## Proving/verifying from Python

See `fedverify/security/snark_prover.py` (`SnarkProver`, `SnarkVerifier`)
and `fedverify/security/witness_builder.py` for building a witness from
real-valued weights/batch/learning-rate. Demos:

```bash
# Honest client proves+verifies; malicious client's forged 50x-scaled
# gradient claim is rejected at witness-generation time (no valid proof
# exists for a false statement, not just "the check failed").
python -m fedverify.experiments.run_snark_demo

# Proof-aware attacker: commits to a self-poisoned (label-flipped) batch
# and proves HONEST computation over it -- the proof correctly VERIFIES,
# demonstrating the circuit proves computation-correctness, not data-
# truthfulness (that's SpectralFilter's job, not the SNARK's).
python -m fedverify.experiments.run_snark_data_poisoning_demo
```

Measured performance (this circuit, this machine): proof generation
~4.7s, verification ~1.2s.
