"""
fedverify/security/gradient_step_ref.py

Pure-Python reference implementation of the SAME fixed-point computation
that fedverify/security/circuits/gradient_step.circom performs in-circuit:
one quantized SGD step of an IN->HID(ReLU)->OUT MLP over a batch, MSE loss.

This is not a "nicer" approximation -- it mirrors the circuit's exact
truncation semantics (TruncDiv = divide magnitude, floor, round toward
zero, reattach sign) instruction-for-instruction, on plain signed Python
ints, so that a witness built from this module's output is guaranteed to
satisfy the circuit's constraints. If this module and the .circom diverge
even by one rounding choice, honest witnesses will fail to satisfy the
circuit -- keep the two in lockstep.
"""

from dataclasses import dataclass
from typing import List

from fedverify.security.circuit_params import BATCH, FRAC_BITS, HID, IN, OUT, SCALE


def trunc_div(value: int, divbits: int = FRAC_BITS) -> int:
    """Signed integer division by 2**divbits, truncating toward zero --
    matches fixed_point.circom's TruncDiv gadget exactly."""
    s = 1 << divbits
    sign = 1 if value >= 0 else -1
    return sign * (abs(value) // s)


@dataclass
class Weights:
    L1W: List[List[int]]  # IN x HID, fixed-point ints
    L1B: List[int]        # HID
    L2W: List[List[int]]  # HID x OUT
    L2B: List[int]        # OUT

    def flatten(self) -> List[int]:
        """Row-major flatten in the exact order main.circom's CommitArray
        loops iterate: L1W (i,h) then L1B (h) then L2W (h,o) then L2B (o)."""
        out = []
        for i in range(IN):
            for h in range(HID):
                out.append(self.L1W[i][h])
        out.extend(self.L1B)
        for h in range(HID):
            for o in range(OUT):
                out.append(self.L2W[h][o])
        out.extend(self.L2B)
        return out


def gradient_step(
    weights: Weights,
    x: List[List[int]],   # BATCH x IN, fixed-point ints
    y: List[List[int]],   # BATCH x OUT, fixed-point ints
    lr: int,               # fixed-point int
) -> Weights:
    """
    Runs one full forward + MSE backward + SGD update, in fixed point,
    exactly mirroring gradient_step.circom section by section.
    """
    L1W, L1B, L2W, L2B = weights.L1W, weights.L1B, weights.L2W, weights.L2B

    # ---- forward ----
    z1 = [[0] * HID for _ in range(BATCH)]
    a1 = [[0] * HID for _ in range(BATCH)]
    mask1 = [[0] * HID for _ in range(BATCH)]
    z2 = [[0] * OUT for _ in range(BATCH)]

    for b in range(BATCH):
        for h in range(HID):
            acc = L1B[h] * SCALE
            for i in range(IN):
                acc += x[b][i] * L1W[i][h]
            z1[b][h] = trunc_div(acc)
            mask1[b][h] = 1 if z1[b][h] >= 0 else 0
            a1[b][h] = z1[b][h] * mask1[b][h]

        for o in range(OUT):
            acc = L2B[o] * SCALE
            for h in range(HID):
                acc += a1[b][h] * L2W[h][o]
            z2[b][o] = trunc_div(acc)

    # ---- backward (MSE) ----
    mse_coeff = (2 * SCALE) // BATCH

    dz2 = [[0] * OUT for _ in range(BATCH)]
    da1 = [[0] * HID for _ in range(BATCH)]
    dz1 = [[0] * HID for _ in range(BATCH)]

    for b in range(BATCH):
        for o in range(OUT):
            diff = z2[b][o] - y[b][o]
            dz2[b][o] = trunc_div(diff * mse_coeff)

        for h in range(HID):
            acc = 0
            for o in range(OUT):
                acc += dz2[b][o] * L2W[h][o]
            da1[b][h] = trunc_div(acc)
            dz1[b][h] = da1[b][h] * mask1[b][h]

    # ---- gradient accumulation ----
    gL2W = [[0] * OUT for _ in range(HID)]
    gL2B = [0] * OUT
    gL1W = [[0] * HID for _ in range(IN)]
    gL1B = [0] * HID

    for h in range(HID):
        for o in range(OUT):
            acc = 0
            for b in range(BATCH):
                acc += a1[b][h] * dz2[b][o]
            gL2W[h][o] = trunc_div(acc)

    for o in range(OUT):
        gL2B[o] = sum(dz2[b][o] for b in range(BATCH))

    for i in range(IN):
        for h in range(HID):
            acc = 0
            for b in range(BATCH):
                acc += x[b][i] * dz1[b][h]
            gL1W[i][h] = trunc_div(acc)

    for h in range(HID):
        gL1B[h] = sum(dz1[b][h] for b in range(BATCH))

    # ---- SGD update ----
    L1Wnew = [[L1W[i][h] - trunc_div(lr * gL1W[i][h]) for h in range(HID)] for i in range(IN)]
    L1Bnew = [L1B[h] - trunc_div(lr * gL1B[h]) for h in range(HID)]
    L2Wnew = [[L2W[h][o] - trunc_div(lr * gL2W[h][o]) for o in range(OUT)] for h in range(HID)]
    L2Bnew = [L2B[o] - trunc_div(lr * gL2B[o]) for o in range(OUT)]

    return Weights(L1W=L1Wnew, L1B=L1Bnew, L2W=L2Wnew, L2B=L2Bnew)
