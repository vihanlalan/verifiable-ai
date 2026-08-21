"""
fedverify/security/quantize.py

Fixed-point <-> field-element conversion matching the convention used by
fedverify/security/circuits/fixed_point.circom: a real value v is
represented as the field element round(v * SCALE) mod FIELD_PRIME, with
negative values wrapping around the prime (two's-complement style), exactly
as circom does natively.
"""

from typing import Union

import numpy as np

from fedverify.security.circuit_params import FIELD_PRIME, SCALE


def to_field(value: Union[float, int]) -> int:
    """Quantizes a real number to a signed fixed-point field element."""
    scaled = round(float(value) * SCALE)
    return scaled % FIELD_PRIME


def from_field(elem: int) -> float:
    """Recovers the real value from a signed fixed-point field element."""
    elem = int(elem) % FIELD_PRIME
    if elem > FIELD_PRIME // 2:
        elem -= FIELD_PRIME
    return elem / SCALE


def array_to_field(arr: np.ndarray) -> list:
    """Quantizes an arbitrary-shape numpy array into a flat list of field
    elements (row-major / C order), matching the flattening order the
    circuit and the witness builder must agree on."""
    return [to_field(v) for v in np.asarray(arr, dtype=np.float64).flatten(order="C")]


def field_to_str_list(elems) -> list:
    """circom/snarkjs witness inputs must be decimal strings, not ints."""
    return [str(int(e) % FIELD_PRIME) for e in elems]
