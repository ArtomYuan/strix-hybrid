"""Quantization type table for GGUF (gsq_rco loader input signal).

Authoritative source: llama.cpp `ggml` type ids and `GGML_QUANT_SIZES`
(block_size, type_size). Expressed as bytes per block:

    nbytes(tensor) = prod(ne[1:]) * (ne[0] // block_size) * type_size
    with the strict rule ne[0] % block_size == 0 for quantized types

Kept as data (not code branches) on purpose: the Placement Engine only cares
about *bytes*, and ADR 0010 says the per-tensor type is a scheduling input.
"""
from __future__ import annotations

from typing import Dict, Tuple

# type_id -> (name, block_size, type_size_bytes)
QUANT_SIZES: Dict[int, Tuple[str, int, int]] = {
    0:  ("F32", 1, 4),
    1:  ("F16", 1, 2),
    2:  ("Q4_0", 32, 18),
    3:  ("Q4_1", 32, 20),
    6:  ("Q5_0", 32, 22),
    7:  ("Q5_1", 32, 24),
    8:  ("Q8_0", 32, 34),
    9:  ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}

# Types that are not part of the GGML type set the engine reads (ADR 0011: the
# engine reads standard GGUF; ROCmFPX-style custom tensor types are refused here
# with an explicit reason instead of silently mis-sizing a tensor).
NON_STANDARD_HINTS = {
    4: "Q4_2 (removed upstream)",
    5: "Q4_3 (removed upstream)",
    31: "Q4_0_4_4 (removed from GGUF)",
    32: "Q4_0_4_8 (removed from GGUF)",
    33: "Q4_0_8_8 (removed from GGUF)",
    36: "IQ4_NL_4_4 (removed from GGUF)",
    37: "IQ4_NL_4_8 (removed from GGUF)",
    38: "IQ4_NL_8_8 (removed from GGUF)",
}


class UnknownQuantTypeError(ValueError):
    """Raised for a tensor type id outside the standard GGML set."""


def type_name(type_id: int) -> str:
    if type_id in QUANT_SIZES:
        return QUANT_SIZES[type_id][0]
    if type_id in NON_STANDARD_HINTS:
        return NON_STANDARD_HINTS[type_id]
    return "UNKNOWN(%d)" % type_id


def block_size(type_id: int) -> int:
    if type_id not in QUANT_SIZES:
        raise UnknownQuantTypeError(
            "tensor type id %d is not readable by this engine (%s); see ADR 0011"
            % (type_id, type_name(type_id)))
    return QUANT_SIZES[type_id][1]


def type_size(type_id: int) -> int:
    if type_id not in QUANT_SIZES:
        raise UnknownQuantTypeError(
            "tensor type id %d is not readable by this engine (%s); see ADR 0011"
            % (type_id, type_name(type_id)))
    return QUANT_SIZES[type_id][2]


def row_size(type_id: int, ne0: int) -> int:
    """Bytes for one row of `ne0` elements of `type_id` (ggml_row_size)."""
    bs = block_size(type_id)
    if bs == 1:
        return ne0 * type_size(type_id)
    if ne0 % bs:
        raise ValueError(
            "ne[0]=%d is not a multiple of block size %d for type %s"
            % (ne0, bs, type_name(type_id)))
    return (ne0 // bs) * type_size(type_id)


def tensor_nbytes(dims, type_id: int) -> int:
    """Exact on-disk byte count of a tensor with ggml-order dims."""
    if not dims:
        raise ValueError("tensor has no dimensions")
    ne0 = dims[0] if len(dims) == 1 else dims[0]
    n = row_size(type_id, ne0)
    for d in dims[1:]:
        n *= d
    return n


def bytes_per_element(dims, type_id: int) -> float:
    n = 1
    for d in dims:
        n *= d
    if not n:
        return 0.0
    return tensor_nbytes(dims, type_id) / float(n)
