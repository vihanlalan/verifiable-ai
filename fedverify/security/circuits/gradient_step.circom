// fedverify/security/circuits/gradient_step.circom
//
// GradientStep -- proves that a client honestly executed ONE quantized SGD
// step of a tiny 1-hidden-layer MLP (IN -> HID -> OUT, ReLU, MSE loss) on a
// batch of BATCH samples drawn from a committed dataset, transitioning from
// weights W0 (bound to public w0Commit) to weights W1 (bound to public
// w1Commit), without revealing the weights or the training samples.
//
// Public inputs:
//   batchRoot  -- Poseidon Merkle root committing the client's local batch
//   w0Commit   -- Poseidon commitment to the initial (pre-training) weights
//   w1Commit   -- Poseidon commitment to the claimed post-training weights
//   lr         -- learning rate, fixed-point scaled by 2^FRAC
//
// Private inputs:
//   x, y                    -- the training batch (revealed only via Merkle leaf)
//   pathElements/pathIndices-- Merkle inclusion proof per sample
//   L1W, L1B, L2W, L2B      -- initial weights (the preimage of w0Commit)
//
// All arithmetic is fixed-point at scale 2^FRAC (see fixed_point.circom for
// the exact convention and range-check argument).
pragma circom 2.0.0;

include "fixed_point.circom";
include "commit.circom";
include "merkle.circom";

template GradientStep(IN, HID, OUT, BATCH, DEPTH, FRAC, PK) {
    var SCALE = 1 << FRAC;

    // ---------------------------------------------------------------
    // Interface
    // ---------------------------------------------------------------
    signal input batchRoot;
    signal input w0Commit;
    signal input w1Commit;
    signal input lr;

    signal input x[BATCH][IN];
    signal input y[BATCH][OUT];
    signal input pathElements[BATCH][DEPTH];
    signal input pathIndices[BATCH][DEPTH];

    signal input L1W[IN][HID];
    signal input L1B[HID];
    signal input L2W[HID][OUT];
    signal input L2B[OUT];

    // ---------------------------------------------------------------
    // 1. Bind W0 to its public commitment
    // ---------------------------------------------------------------
    var W_LEN = IN * HID + HID + HID * OUT + OUT;

    component w0commit = CommitArray(W_LEN);
    var wi = 0;
    for (var i = 0; i < IN; i++)  { for (var h = 0; h < HID; h++) { w0commit.in[wi] <== L1W[i][h]; wi++; } }
    for (var h = 0; h < HID; h++) { w0commit.in[wi] <== L1B[h]; wi++; }
    for (var h = 0; h < HID; h++) { for (var o = 0; o < OUT; o++) { w0commit.in[wi] <== L2W[h][o]; wi++; } }
    for (var o = 0; o < OUT; o++) { w0commit.in[wi] <== L2B[o]; wi++; }
    w0commit.out === w0Commit;

    // ---------------------------------------------------------------
    // 2. Per-sample Merkle inclusion (binds the batch to batchRoot)
    // ---------------------------------------------------------------
    component leafCommit[BATCH];
    component merkle[BATCH];
    for (var b = 0; b < BATCH; b++) {
        leafCommit[b] = CommitArray(IN + OUT);
        for (var i = 0; i < IN; i++)  { leafCommit[b].in[i] <== x[b][i]; }
        for (var o = 0; o < OUT; o++) { leafCommit[b].in[IN + o] <== y[b][o]; }

        merkle[b] = MerkleProof(DEPTH);
        merkle[b].leaf <== leafCommit[b].out;
        for (var d = 0; d < DEPTH; d++) {
            merkle[b].pathElements[d] <== pathElements[b][d];
            merkle[b].pathIndices[d]  <== pathIndices[b][d];
        }
        merkle[b].root === batchRoot;
    }

    // ---------------------------------------------------------------
    // 3. Forward pass: z1 = x.L1W + L1B ; a1 = ReLU(z1) ; z2 = a1.L2W + L2B
    // ---------------------------------------------------------------
    signal z1acc[BATCH][HID][IN + 1];
    signal z1raw[BATCH][HID];
    component z1trunc[BATCH][HID];
    component z1relu[BATCH][HID];
    signal z1[BATCH][HID];
    signal a1[BATCH][HID];
    signal mask1[BATCH][HID];

    signal z2acc[BATCH][OUT][HID + 1];
    signal z2raw[BATCH][OUT];
    component z2trunc[BATCH][OUT];
    signal z2[BATCH][OUT];

    for (var b = 0; b < BATCH; b++) {
        for (var h = 0; h < HID; h++) {
            z1acc[b][h][0] <== L1B[h] * SCALE;
            for (var i = 0; i < IN; i++) {
                z1acc[b][h][i + 1] <== z1acc[b][h][i] + x[b][i] * L1W[i][h];
            }
            z1raw[b][h] <== z1acc[b][h][IN];

            z1trunc[b][h] = TruncDiv(PK, FRAC);
            z1trunc[b][h].in <== z1raw[b][h];
            z1[b][h] <== z1trunc[b][h].out;

            z1relu[b][h] = ReLU(PK);
            z1relu[b][h].in <== z1[b][h];
            a1[b][h]    <== z1relu[b][h].out;
            mask1[b][h] <== z1relu[b][h].mask;
        }

        for (var o = 0; o < OUT; o++) {
            z2acc[b][o][0] <== L2B[o] * SCALE;
            for (var h = 0; h < HID; h++) {
                z2acc[b][o][h + 1] <== z2acc[b][o][h] + a1[b][h] * L2W[h][o];
            }
            z2raw[b][o] <== z2acc[b][o][HID];

            z2trunc[b][o] = TruncDiv(PK, FRAC);
            z2trunc[b][o].in <== z2raw[b][o];
            z2[b][o] <== z2trunc[b][o].out;
        }
    }

    // ---------------------------------------------------------------
    // 4. Backward pass (MSE loss): dz2 = (2/BATCH)*(z2 - y)
    // ---------------------------------------------------------------
    var MSE_COEFF = (2 * SCALE) \ BATCH; // compile-time constant, scale SCALE

    signal diff2[BATCH][OUT];
    signal dz2raw[BATCH][OUT];
    component dz2trunc[BATCH][OUT];
    signal dz2[BATCH][OUT];

    signal da1acc[BATCH][HID][OUT + 1];
    signal da1raw[BATCH][HID];
    component da1trunc[BATCH][HID];
    signal da1[BATCH][HID];
    signal dz1[BATCH][HID];

    for (var b = 0; b < BATCH; b++) {
        for (var o = 0; o < OUT; o++) {
            diff2[b][o]  <== z2[b][o] - y[b][o];
            dz2raw[b][o] <== diff2[b][o] * MSE_COEFF;

            dz2trunc[b][o] = TruncDiv(PK, FRAC);
            dz2trunc[b][o].in <== dz2raw[b][o];
            dz2[b][o] <== dz2trunc[b][o].out;
        }

        for (var h = 0; h < HID; h++) {
            da1acc[b][h][0] <== 0;
            for (var o = 0; o < OUT; o++) {
                da1acc[b][h][o + 1] <== da1acc[b][h][o] + dz2[b][o] * L2W[h][o];
            }
            da1raw[b][h] <== da1acc[b][h][OUT];

            da1trunc[b][h] = TruncDiv(PK, FRAC);
            da1trunc[b][h].in <== da1raw[b][h];
            da1[b][h] <== da1trunc[b][h].out;

            // ReLU derivative: pass gradient through only where z1 >= 0
            dz1[b][h] <== da1[b][h] * mask1[b][h];
        }
    }

    // ---------------------------------------------------------------
    // 5. Gradient accumulation over the batch
    // ---------------------------------------------------------------
    signal gL2Wacc[HID][OUT][BATCH + 1];
    signal gL2Wraw[HID][OUT];
    component gL2Wtrunc[HID][OUT];
    signal gL2W[HID][OUT];

    signal gL2Bacc[OUT][BATCH + 1];
    signal gL2B[OUT];

    signal gL1Wacc[IN][HID][BATCH + 1];
    signal gL1Wraw[IN][HID];
    component gL1Wtrunc[IN][HID];
    signal gL1W[IN][HID];

    signal gL1Bacc[HID][BATCH + 1];
    signal gL1B[HID];

    for (var h = 0; h < HID; h++) {
        for (var o = 0; o < OUT; o++) {
            gL2Wacc[h][o][0] <== 0;
            for (var b = 0; b < BATCH; b++) {
                gL2Wacc[h][o][b + 1] <== gL2Wacc[h][o][b] + a1[b][h] * dz2[b][o];
            }
            gL2Wraw[h][o] <== gL2Wacc[h][o][BATCH];

            gL2Wtrunc[h][o] = TruncDiv(PK, FRAC);
            gL2Wtrunc[h][o].in <== gL2Wraw[h][o];
            gL2W[h][o] <== gL2Wtrunc[h][o].out;
        }
    }

    for (var o = 0; o < OUT; o++) {
        gL2Bacc[o][0] <== 0;
        for (var b = 0; b < BATCH; b++) {
            gL2Bacc[o][b + 1] <== gL2Bacc[o][b] + dz2[b][o];
        }
        gL2B[o] <== gL2Bacc[o][BATCH];
    }

    for (var i = 0; i < IN; i++) {
        for (var h = 0; h < HID; h++) {
            gL1Wacc[i][h][0] <== 0;
            for (var b = 0; b < BATCH; b++) {
                gL1Wacc[i][h][b + 1] <== gL1Wacc[i][h][b] + x[b][i] * dz1[b][h];
            }
            gL1Wraw[i][h] <== gL1Wacc[i][h][BATCH];

            gL1Wtrunc[i][h] = TruncDiv(PK, FRAC);
            gL1Wtrunc[i][h].in <== gL1Wraw[i][h];
            gL1W[i][h] <== gL1Wtrunc[i][h].out;
        }
    }

    for (var h = 0; h < HID; h++) {
        gL1Bacc[h][0] <== 0;
        for (var b = 0; b < BATCH; b++) {
            gL1Bacc[h][b + 1] <== gL1Bacc[h][b] + dz1[b][h];
        }
        gL1B[h] <== gL1Bacc[h][BATCH];
    }

    // ---------------------------------------------------------------
    // 6. SGD update: W1 = W0 - lr * grad
    // ---------------------------------------------------------------
    signal L1Wdraw[IN][HID];
    component L1Wdtrunc[IN][HID];
    signal L1Wnew[IN][HID];

    signal L1Bdraw[HID];
    component L1Bdtrunc[HID];
    signal L1Bnew[HID];

    signal L2Wdraw[HID][OUT];
    component L2Wdtrunc[HID][OUT];
    signal L2Wnew[HID][OUT];

    signal L2Bdraw[OUT];
    component L2Bdtrunc[OUT];
    signal L2Bnew[OUT];

    for (var i = 0; i < IN; i++) {
        for (var h = 0; h < HID; h++) {
            L1Wdraw[i][h] <== lr * gL1W[i][h];
            L1Wdtrunc[i][h] = TruncDiv(PK, FRAC);
            L1Wdtrunc[i][h].in <== L1Wdraw[i][h];
            L1Wnew[i][h] <== L1W[i][h] - L1Wdtrunc[i][h].out;
        }
    }

    for (var h = 0; h < HID; h++) {
        L1Bdraw[h] <== lr * gL1B[h];
        L1Bdtrunc[h] = TruncDiv(PK, FRAC);
        L1Bdtrunc[h].in <== L1Bdraw[h];
        L1Bnew[h] <== L1B[h] - L1Bdtrunc[h].out;
    }

    for (var h = 0; h < HID; h++) {
        for (var o = 0; o < OUT; o++) {
            L2Wdraw[h][o] <== lr * gL2W[h][o];
            L2Wdtrunc[h][o] = TruncDiv(PK, FRAC);
            L2Wdtrunc[h][o].in <== L2Wdraw[h][o];
            L2Wnew[h][o] <== L2W[h][o] - L2Wdtrunc[h][o].out;
        }
    }

    for (var o = 0; o < OUT; o++) {
        L2Bdraw[o] <== lr * gL2B[o];
        L2Bdtrunc[o] = TruncDiv(PK, FRAC);
        L2Bdtrunc[o].in <== L2Bdraw[o];
        L2Bnew[o] <== L2B[o] - L2Bdtrunc[o].out;
    }

    // ---------------------------------------------------------------
    // 7. Bind W1 to its public commitment
    // ---------------------------------------------------------------
    component w1commit = CommitArray(W_LEN);
    var wj = 0;
    for (var i = 0; i < IN; i++)  { for (var h = 0; h < HID; h++) { w1commit.in[wj] <== L1Wnew[i][h]; wj++; } }
    for (var h = 0; h < HID; h++) { w1commit.in[wj] <== L1Bnew[h]; wj++; }
    for (var h = 0; h < HID; h++) { for (var o = 0; o < OUT; o++) { w1commit.in[wj] <== L2Wnew[h][o]; wj++; } }
    for (var o = 0; o < OUT; o++) { w1commit.in[wj] <== L2Bnew[o]; wj++; }
    w1commit.out === w1Commit;
}
