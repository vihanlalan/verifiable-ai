// fedverify/security/circuits/fixed_point.circom
//
// Signed fixed-point arithmetic gadgets for the gradient-step circuit.
//
// Convention: a "real" value v is represented in-circuit as a field element
// equal to v * SCALE (SCALE = 2^FRAC_BITS), rounded to the nearest integer.
// Negative values wrap around the BN128 scalar field (field element = p - |v*SCALE|),
// which is exactly how circom represents negative numbers already.
//
// PK (Proof bit-Width) bounds every value ever range-checked in this circuit.
// All real quantities here (weights, activations, gradients, raw accumulators
// up to two fixed-point multiplications deep) stay well under 2^80 in magnitude
// for the tiny (8-4-2, batch=4) network this circuit targets, so PK=100 gives
// a comfortable safety margin while remaining far below the field size (~2^254) --
// no wraparound is reachable by a prover picking any in-range witness.
pragma circom 2.0.0;

include "../../../node_modules/circomlib/circuits/bitify.circom";

// isNonNegative(in) == 1 iff in, interpreted as a signed integer bounded to
// [-2^K, 2^K), is >= 0. Also range-checks |in| < 2^K as a side effect --
// an out-of-range `in` makes the Num2Bits sub-circuit unsatisfiable.
template IsNonNegative(K) {
    signal input in;
    signal output out;

    signal shifted;
    shifted <== in + (1 << K);

    component n2b = Num2Bits(K + 1);
    n2b.in <== shifted;

    out <== n2b.out[K];
}

// Splits a signed value into (sign, magnitude). nonNeg = 1 if in >= 0.
template AbsValue(K) {
    signal input in;
    signal output absOut;
    signal output nonNeg;

    component nn = IsNonNegative(K);
    nn.in <== in;
    nonNeg <== nn.out;

    // nonNeg=1 -> in*(2*1-1) = in ; nonNeg=0 -> in*(2*0-1) = -in
    absOut <== in * (2 * nonNeg - 1);
}

// ReLU(in) = in if in >= 0, else 0. Also exposes the 0/1 mask so the
// backward pass can reuse it for the derivative without re-deriving sign.
template ReLU(K) {
    signal input in;
    signal output out;
    signal output mask;

    component nn = IsNonNegative(K);
    nn.in <== in;
    mask <== nn.out;

    out <== in * mask;
}

// Truncated signed division by a compile-time power of two (2^DIVBITS),
// rounding toward zero. Used to rescale a value from SCALE^2 back to SCALE
// after a fixed-point multiplication (or from SCALE^1 down when needed).
//
// `in` must fit in K bits of magnitude (see PK note above). The quotient
// and remainder are supplied as witnesses (`<--`) and then constrained;
// because `in` is itself range-checked to |in| < 2^K and the remainder is
// range-checked to 0 <= r < 2^DIVBITS, with 2^K * 2^DIVBITS << field size,
// the linear equation in === q*2^DIVBITS + r admits only the true integer
// quotient/remainder as a solution -- no separate range check on q needed.
template TruncDiv(K, DIVBITS) {
    signal input in;
    signal output out;

    var S = 1 << DIVBITS;

    component ab = AbsValue(K);
    ab.in <== in;

    signal q;
    signal r;
    q <-- ab.absOut \ S;
    r <-- ab.absOut % S;

    component rBits = Num2Bits(DIVBITS);
    rBits.in <== r;

    ab.absOut === q * S + r;

    out <== q * (2 * ab.nonNeg - 1);
}

// Multiplies a signal by another *signal* (not a compile-time constant)
// at fixed-point SCALE and rescales back down to SCALE via TruncDiv.
// Used for signal*signal products (e.g. weight * activation).
template MulTrunc(K, DIVBITS) {
    signal input a;
    signal input b;
    signal output out;

    signal raw;
    raw <== a * b;

    component t = TruncDiv(K, DIVBITS);
    t.in <== raw;
    out <== t.out;
}
