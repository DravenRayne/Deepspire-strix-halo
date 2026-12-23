"""NumPy reference for EXL3 mul1 linear tensors, ported from Crucible.

Provenance
----------
Adapted from Crucible ``ref/exl3_ref.py`` at release v0.53.0, peeled commit
``10260e8024e3aec8eb0b386f51f3f64fc2481694`` (annotated tag object
``2e75d5f5456f7478cf4490b5112f0e341ae3e555``). Crucible is Apache-2.0;
this file keeps that licence notice and adds the DeepRiver host-oracle
helpers below.

The codebook values and trellis decoder states are bit-exact. The reference
also implements the activation transform rounding contract used by Crucible's
host and device EXL3 paths (round input half, multiply ``suh``, WHT128, round
to half) and an explicit FP32/BF16 output-epilogue rounding switch. The
middle dot of ``matvec`` uses a portable FP32 NumPy dot, not an NVIDIA or
AMD MMA accumulation order; ``host_mul1_matvec`` instead mirrors the fixed
tile/lane/row accumulation order of ``runtime/exl3_format.h`` bit-for-bit.
"""
from __future__ import annotations

import json
import struct
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np

HAD_SIZE = 128
# Crucible geometry.h kHadNorm / ref/exl3_ref.py HAD_SCALE.
HAD_SCALE = np.float32(0.088388347648)
MUL1 = 0x83DCD12D
MCG = 0xCBAC1FED
MUL24 = 0x00DCD12D
S_FIX = np.float32(4 * 887 / 131072)  # 0.027069091796875, EXL3-INT8 grid step
MUL24_FORMS = ("mul24", "int8mul24")

# Gemm/Dsv41 layout constants shared with runtime/exl3_format.h.
DSV41_EXL3_LAYERS = 40
DSV41_EXL3_EXPERTS = 384
DSV41_EXL3_HIDDEN = 5120
DSV41_EXL3_INTER = 2304
DSV41_EXL3_SECTION_ALIGN = 256
DSV41_EXL3_RECORD_ALIGN = 4096
DSV41_VERIFY_MAX_ROWS = 6
DSV41_MULTI_ROW_MAX_SLOTS = 8
DSV41_ROUTE_ROWS_SMALL = 32
DSV41_ROUTE_ROWS_WIDE = 128
DSV41_PACKED_MIN_ROWS = 64
DSV41_ROUTE_EXPERTS = 512
DSV41_GROUP_SLOTS = 384


def _bitrate(bits: float) -> tuple[int, bool]:
    bits = float(bits)
    if not np.isfinite(bits) or bits * 2 != int(bits * 2):
        raise ValueError("EXL3 bitrate must be integer or half-integer")
    whole = int(bits)
    half = bits != whole
    if not (1 <= whole <= (6 if half else 8)):
        raise ValueError("Supported bitrates: 1..8 and 1.5..6.5")
    return whole, half


def is_half_k(k: int) -> bool:
    return k > 8 and k % 10 == 5 and 1 <= k // 10 <= 6


def is_supported_exl3_k(k: int) -> bool:
    return (1 <= k <= 8) or is_half_k(k)


def is_supported_routed_width(k: int) -> bool:
    """Mia's routed/MTP experts only use K=1, 1.5, 2, 2.5 (codes 1,15,2,25)."""
    return k in (1, 15, 2, 25)


def width_code_from_trellis_words(words_u16: int) -> int:
    if words_u16 == 24:
        return 15
    if words_u16 == 40:
        return 25
    if words_u16 == 56:
        return 35
    if words_u16 == 72:
        return 45
    if words_u16 == 88:
        return 55
    if words_u16 == 104:
        return 65
    if 16 <= words_u16 <= 128 and words_u16 % 16 == 0:
        return words_u16 // 16
    return 0


def tile_dwords(k: int) -> int:
    if is_half_k(k):
        return 4 * (2 * (k // 10) + 1)
    if 1 <= k <= 8:
        return 8 * k
    raise ValueError(f"unsupported EXL3 width code {k}")


def k_value(k: int) -> float:
    return k // 10 + 0.5 if is_half_k(k) else float(k)


def tensor_core_perm() -> np.ndarray:
    """Position i in decoder order maps to row-major tile element perm[i]."""
    lane = np.arange(32)
    rows = 2 * (lane % 4)
    cols = lane // 4
    return np.stack(
        [
            rows * 16 + cols,
            (rows + 1) * 16 + cols,
            (rows + 8) * 16 + cols,
            (rows + 9) * 16 + cols,
            rows * 16 + cols + 8,
            (rows + 1) * 16 + cols + 8,
            (rows + 8) * 16 + cols + 8,
            (rows + 9) * 16 + cols + 8,
        ],
        axis=-1,
    ).reshape(256)


def frag_perm() -> np.ndarray:
    """mul24 tile order (not used by Mia; kept for Crucible parity)."""
    t = np.arange(256)
    return (8 * (t // 128) + t % 8) * 16 + (t // 8) % 16


def tile_perm(codebook: str) -> np.ndarray:
    return frag_perm() if codebook in MUL24_FORMS else tensor_core_perm()


def _align_bit(hi: int, lo: int, shift: int) -> int:
    return (((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)) >> (shift & 31) & 0xFFFFFFFF


def lane_window_for_test(k: int, t: int) -> tuple[int, int]:
    """Mirror runtime/exl3_format.h LaneWindow<K> (k is the width code)."""
    if is_half_k(k):
        ka = k // 10
        tiles = tile_dwords(k)
        s = 4 * t * (2 * ka + 1) + ka - 16
        dw = (s - 1) // 32 if s - 1 >= 0 else -((32 - s) // 32)
        return ((dw % tiles) + tiles) % tiles, s - dw * 32
    if not (1 <= k <= 8):
        raise ValueError(f"unsupported width code {k}")
    s = (8 * t + 1) * k - 16
    dw = (s - 1) // 32 if s - 1 >= 0 else -((32 - s) // 32)
    return ((dw % (8 * k)) + 8 * k) % (8 * k), s - dw * 32


def lane_states_for_test(k: int, w0: int, w1: int, w2: int, shift: int) -> np.ndarray:
    """Mirror runtime/exl3_format.h LaneStates<K> (low 16 bits of each state)."""
    a0 = _align_bit(w0, w1, 32 - shift)
    a1 = _align_bit(w1, w2, 32 - shift)
    out = np.empty(8, dtype=np.uint32)
    if is_half_k(k):
        ka = k // 10
        for j in range(8):
            end = j * ka + (j + 1) // 2 + 16
            out[j] = (a0 >> (32 - end)) if end <= 32 else _align_bit(a0, a1, 64 - end)
        return out
    a2 = _align_bit(w2, 0, 32 - shift) if 7 * k + 16 > 64 else 0
    for j in range(8):
        end = j * k + 16
        if end <= 32:
            out[j] = a0 >> (32 - end)
        elif 7 * k + 16 <= 64 or end <= 64:
            out[j] = _align_bit(a0, a1, 64 - end)
        else:
            out[j] = _align_bit(a1, a2, 96 - end)
    return out


def decode_tile_symbols(packed: np.ndarray, bits: float | None = None) -> np.ndarray:
    """Return 256 uint16 decoder states per tile, in tensor-core order.

    ``packed[..., 16*K]`` contains little-endian int16 storage words. The
    16-bit window wraps around within the same tile.
    """
    packed = np.asarray(packed)
    if packed.ndim < 1 or packed.dtype.kind not in "iu" or packed.dtype.itemsize != 2:
        raise ValueError("packed must contain 16-bit integers")
    bits = packed.shape[-1] / 16 if bits is None else bits
    whole, half = _bitrate(bits)
    if packed.shape[-1] != 16 * float(bits):
        raise ValueError("Packed word count does not match bitrate")
    words16 = packed.astype("<u2", copy=False)
    words = words16[..., 0::2].astype(np.uint32) | (
        words16[..., 1::2].astype(np.uint32) << 16
    )
    widths = whole + (
        np.arange(256) % 2 if half else np.zeros(256, dtype=np.int64)
    )
    ends = np.cumsum(widths) + int(256 * float(bits))
    starts = ends - 16
    first = starts // 32
    last = (ends - 1) // 32
    shift = (last + 1) * 32 - ends
    a = words[..., first % words.shape[-1]].astype(np.uint64)
    b = words[..., last % words.shape[-1]].astype(np.uint64)
    return (((a << 32 | b) >> shift.astype(np.uint64)) & 65535).astype(np.uint16)


def _byte_sum(states: np.ndarray, mult: int) -> np.ndarray:
    product = (
        np.asarray(states, dtype=np.uint16).astype(np.uint64) * mult
    ) & 0xFFFFFFFF
    return sum((product >> shift) & 255 for shift in (0, 8, 16, 24))


def int8mul24_q(states: np.ndarray) -> np.ndarray:
    return ((_byte_sum(states, MUL24).astype(np.int64) - 509) >> 2).astype(
        np.int8
    )


def decode_codebook(states: np.ndarray, codebook: str = "mul1") -> np.ndarray:
    """Decode states to exact fp16 codebook values, including half FMA rounding."""
    states = np.asarray(states, dtype=np.uint16).astype(np.uint64)
    if codebook == "int8mul24":
        return int8mul24_q(states).astype(np.float32) * S_FIX
    if codebook in ("mul1", "mul24"):
        byte_sum = _byte_sum(states, MUL1 if codebook == "mul1" else MUL24)
        h = (np.uint16(0x6400) + byte_sum.astype(np.uint16)).view(np.float16)
        inv = np.array(0x1EEE, dtype=np.uint16).view(np.float16).astype(
            np.float64
        )
        bias = np.array(0xC931, dtype=np.uint16).view(np.float16).astype(
            np.float64
        )
        # Binary64 represents these fp16 operands' product + sum exactly.
        return (h.astype(np.float64) * inv + bias).astype(np.float16)
    if codebook not in ("mcg", "3inst"):
        raise ValueError("Unknown codebook")
    product = (
        states * (MCG if codebook == "mcg" else 89226354)
        + (0 if codebook == "mcg" else 64248484)
    ) & 0xFFFFFFFF
    value = (product & 0x8FFF8FFF) ^ 0x3B603B60
    low = (value & 65535).astype(np.uint16).view(np.float16)
    high = (value >> 16).astype(np.uint16).view(np.float16)
    return (low.astype(np.float32) + high.astype(np.float32)).astype(np.float16)


def stored_codebook(stored: Mapping[str, np.ndarray]) -> str:
    if "mul1" in stored and "mcg" in stored:
        raise ValueError("Ambiguous codebook markers")
    if "mcg" in stored or "mul1" not in stored:
        codebook = "mcg" if "mcg" in stored else "3inst"
        if codebook == "mcg":
            marker = np.asarray(stored["mcg"])
            if marker.size != 1 or (
                int(marker.item()) & 0xFFFFFFFF
            ) != MCG:
                raise ValueError("Unsupported codebook multiplier marker")
        return codebook
    marker = np.asarray(stored["mul1"])
    if marker.size != 1:
        raise ValueError(
            f"Unsupported codebook multiplier marker of {marker.size} values"
        )
    return codebook_of(int(marker.item()))


def codebook_of(marker: int) -> str:
    """'mul1' or 'mul24' for a .mul1 value (signed or unsigned 32-bit)."""
    value = int(marker) & 0xFFFFFFFF
    if value not in (MUL1, MUL24):
        raise ValueError(
            f"Unsupported codebook multiplier marker {value:#010x}: "
            f"mul1 is 0x83DCD12D, mul24 is 0x00DCD12D"
        )
    return "mul1" if value == MUL1 else "mul24"


def require_mul1_marker(marker: int) -> None:
    """First-pass DeepRiver rule: only the mul1 marker 0x83DCD12D is accepted."""
    value = int(marker) & 0xFFFFFFFF
    if value != MUL1:
        raise ValueError(
            f"unsupported EXL3 codebook marker {value:#010x}; "
            "only mul1 (0x83DCD12D) is supported"
        )


def _stored(
    stored: Mapping[str, np.ndarray], codebook: str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    trellis = np.asarray(stored["trellis"])
    suh, svh = np.asarray(stored["suh"]), np.asarray(stored["svh"])
    if trellis.ndim != 3 or trellis.shape[:2] != (
        suh.size // 16,
        svh.size // 16,
    ):
        raise ValueError("Trellis shape disagrees with scales")
    if suh.ndim != 1 or svh.ndim != 1 or suh.size % 128 or svh.size % 128:
        raise ValueError("Linear dimensions must be multiples of 128")
    if suh.dtype != np.float16 or svh.dtype != np.float16:
        raise ValueError("suh and svh must be fp16")
    marked = stored_codebook(stored)
    if codebook is None or codebook == marked:
        codebook = marked
    elif not (marked == "mul24" and codebook in MUL24_FORMS):
        raise ValueError(
            f"Codebook {codebook} does not match the marker ({marked}); "
            f"only a mul24 marker has the forms {MUL24_FORMS}"
        )
    if trellis.shape[-1] % 16 and codebook != "mul1":
        raise ValueError("Half-integer bitrates require mul1")
    return trellis, suh, svh, codebook


def reconstruct_inner(
    stored_tensors: Mapping[str, np.ndarray], codebook: str | None = None
) -> np.ndarray:
    """Return the rotated-basis decoded matrix [input, output] as fp16."""
    trellis, suh, svh, codebook = _stored(stored_tensors, codebook)
    tiles = trellis.reshape(-1, trellis.shape[-1])
    perm = tile_perm(codebook)
    decoded = np.empty(
        (tiles.shape[0], 256),
        dtype=np.float32 if codebook == "int8mul24" else np.float16,
    )
    for first in range(0, tiles.shape[0], 1024):
        states = decode_tile_symbols(tiles[first : first + 1024])
        decoded[first : first + 1024, perm] = decode_codebook(
            states, codebook
        )
    return (
        decoded.reshape(trellis.shape[0], trellis.shape[1], 16, 16)
        .transpose(0, 2, 1, 3)
        .reshape(suh.size, svh.size)
    )


def _had_matrix() -> np.ndarray:
    h = np.ones((1, 1), dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h * HAD_SCALE


def reconstruct(
    stored_tensors: Mapping[str, np.ndarray], codebook: str | None = None
) -> np.ndarray:
    """get_weight_tensor rounding: fp32 Had matmul, fp16 after each transform/scale."""
    _, suh, svh, _ = _stored(stored_tensors, codebook)
    inner = reconstruct_inner(stored_tensors, codebook)
    h = _had_matrix()
    left = (
        (h @ inner.astype(np.float32).reshape(-1, 128, svh.size))
        .reshape(inner.shape)
        .astype(np.float16)
    )
    left_scaled = (
        left.astype(np.float32) * suh.astype(np.float32)[:, None]
    ).astype(np.float16)
    right = (
        (
            left_scaled.astype(np.float32).reshape(suh.size, -1, 128) @ h
        )
        .reshape(inner.shape)
        .astype(np.float16)
    )
    return (
        (right.astype(np.float32) * svh.astype(np.float32)[None, :])
        .astype(np.float16)
        .astype(np.float32)
    )


def hadamard_kernel(
    x: np.ndarray,
    pre_scale: np.ndarray | None = None,
    post_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Natural-order 128 butterfly and its conversion points (fp16/fp32)."""
    x = np.asarray(x)
    if x.dtype not in [np.dtype("float16"), np.dtype("float32")] or x.shape[
        -1
    ] % 128:
        raise ValueError(
            "Hadamard input must be fp16/fp32 with 128-divisible width"
        )
    dtype = x.dtype
    scaled = (
        x
        if pre_scale is None
        else (
            x.astype(np.float32) * np.asarray(pre_scale, dtype=np.float32)
        ).astype(dtype)
    )
    v = scaled.astype(np.float32).reshape(*x.shape[:-1], -1, 128)
    for stride in [1, 2, 4, 8, 16, 32, 64]:
        pair = v.reshape(*v.shape[:-1], -1, 2, stride)
        low, high = pair[..., 0, :], pair[..., 1, :]
        v = np.stack([low + high, low - high], axis=-2).reshape(v.shape)
    result = (v * HAD_SCALE).reshape(x.shape).astype(dtype)
    if post_scale is not None:
        result = (
            result.astype(np.float32)
            * np.asarray(post_scale, dtype=np.float32)
        ).astype(dtype)
    return result


def matvec(
    x: np.ndarray,
    stored_tensors: Mapping[str, np.ndarray],
    out_dtype: np.dtype = np.float16,
    codebook: str | None = None,
) -> np.ndarray:
    """GEMV stage order; FP32 BLAS dot is a portable, not MMA-bit-exact, oracle."""
    _, suh, svh, codebook = _stored(stored_tensors, codebook)
    x = np.asarray(x, dtype=np.float16)
    if x.shape != (suh.size,):
        raise ValueError("x must be one input vector")
    xh = hadamard_kernel(x, pre_scale=suh)
    dtype = np.dtype(out_dtype)
    if dtype not in [np.dtype("float16"), np.dtype("float32")]:
        raise ValueError("out_dtype must be fp16 or fp32")
    rotated = (
        xh.astype(np.float32)
        @ reconstruct_inner(stored_tensors, codebook).astype(np.float32)
    ).astype(dtype)
    output = hadamard_kernel(rotated, post_scale=svh)
    if "bias" in stored_tensors:
        output = (
            output.astype(np.float32)
            + np.asarray(stored_tensors["bias"], dtype=np.float32)
        ).astype(dtype)
    return output


# ---------------------------------------------------------------------------
# DeepRiver host-oracle additions (S1 M0)
# ---------------------------------------------------------------------------


def _as_f16_f32(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == np.uint16:
        return arr.view(np.float16).astype(np.float32)
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    return arr.astype(np.float16).astype(np.float32)


def round_f16(values: np.ndarray) -> np.ndarray:
    """Round float32 values to binary16 and return them as float32 values."""
    return np.asarray(values, dtype=np.float32).astype(np.float16).astype(
        np.float32
    )


def round_bf16(values: np.ndarray) -> np.ndarray:
    """Bit-exact Dsv41RoundBf16 (round-to-nearest-even, NaN quieting)."""
    arr = np.asarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    with np.errstate(over="ignore"):
        is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        nan_bits = (bits | np.uint32(0x00400000)) & np.uint32(0xFFFF0000)
        bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
        normal_bits = (bits + bias) & np.uint32(0xFFFF0000)
        out_bits = np.where(is_nan, nan_bits, normal_bits).astype(np.uint32)
    return out_bits.view(np.float32)


def host_wht128(values: np.ndarray) -> np.ndarray:
    """Crucible HostWht128Norm: natural-order butterfly, fp32, kHadNorm."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] % 128:
        raise ValueError("WHT128 input width must be a multiple of 128")
    shape = arr.shape
    v = arr.reshape(*shape[:-1], -1, 128).copy()
    for stride in (1, 2, 4, 8, 16, 32, 64):
        pair = v.reshape(*v.shape[:-1], -1, 2, stride)
        low, high = pair[..., 0, :], pair[..., 1, :]
        v = np.stack([low + high, low - high], axis=-2).reshape(v.shape)
    v = (v * HAD_SCALE).astype(np.float32)
    return v.reshape(shape)


def activation_transform(
    x: np.ndarray,
    suh: np.ndarray,
    f16_rounding: bool = True,
) -> np.ndarray:
    """Input transform: round_h(round_h(x) * suh), WHT128, round_h (fp16 xh)."""
    x_f = np.asarray(x, dtype=np.float32)
    suh_f = _as_f16_f32(suh)
    if x_f.shape != suh_f.shape or x_f.shape[-1] % 128:
        raise ValueError("activation transform shape does not match suh")
    if f16_rounding:
        scaled = round_f16(round_f16(x_f) * suh_f)
    else:
        scaled = (x_f * suh_f).astype(np.float32)
    out = host_wht128(scaled)
    if f16_rounding:
        out = round_f16(out)
    return out


def output_epilogue(
    partial: np.ndarray,
    svh: np.ndarray,
    bias: np.ndarray | None = None,
    round_bf16_output: bool = False,
) -> np.ndarray:
    """WHT128 + svh output transform with optional bias and BF16 rounding."""
    parts = np.asarray(partial, dtype=np.float32)
    if parts.ndim == 1:
        parts = parts[None, :]
    acc = np.zeros_like(parts[0], dtype=np.float32)
    for row in parts:
        acc = (acc + row).astype(np.float32)
    svh_f = _as_f16_f32(svh)
    if acc.shape != svh_f.shape or acc.shape[0] % 128:
        raise ValueError("output epilogue shape does not match svh")
    out = host_wht128(acc)
    out = (out * svh_f).astype(np.float32)
    if bias is not None:
        bias_f = _as_f16_f32(bias)
        out = (out + bias_f).astype(np.float32)
    if round_bf16_output:
        out = round_bf16(out)
    return out


def swiglu_oracle(
    gate: np.ndarray,
    up: np.ndarray,
    route_w: np.ndarray | None = None,
    limit: float = 10.0,
    round_bf16_output: bool = False,
) -> np.ndarray:
    """Deepspire ds41_v41_swiglu FP32 lane with optional BF16 epilogue rounding."""
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    if limit > 0.0:
        lim = np.float32(limit)
        u = np.minimum(np.maximum(u, -lim), lim).astype(np.float32)
        g = np.minimum(g, lim).astype(np.float32)
    silu = (g / (np.float32(1.0) + np.exp(-g))).astype(np.float32)
    value = (silu * u).astype(np.float32)
    if route_w is not None:
        value = (np.asarray(route_w, dtype=np.float32) * value).astype(
            np.float32
        )
    if round_bf16_output:
        value = round_bf16(value)
    return value


def repack_trellis_to_crucible(trellis_i16: np.ndarray, k: int | None = None) -> np.ndarray:
    """Repack safetensors [A,B,words_u16] I16 to Crucible [B,A,TileDwords] U32."""
    trellis = np.ascontiguousarray(trellis_i16, dtype="<i2")
    if trellis.ndim != 3:
        raise ValueError("trellis must be [A, B, words]")
    a_blocks, b_blocks, words = trellis.shape
    if k is None:
        k = width_code_from_trellis_words(words)
    if not is_supported_exl3_k(k):
        raise ValueError(f"unsupported EXL3 width code {k}")
    t_dwords = tile_dwords(k)
    if words != 2 * t_dwords:
        raise ValueError(
            f"trellis words {words} do not match width code {k} ({2 * t_dwords})"
        )
    raw = trellis.view(np.uint8).reshape(a_blocks, b_blocks, t_dwords * 4)
    swapped = np.ascontiguousarray(raw.transpose(1, 0, 2))
    return swapped.view("<u4").reshape(b_blocks, a_blocks, t_dwords).copy()


def unpack_crucible_tiles(
    tiles: np.ndarray, in_dim: int, out_dim: int, k: int
) -> np.ndarray:
    """Inverse of repack_trellis_to_crucible: [B,A,T] U32 to [A,B,words] I16."""
    tiles = np.asarray(tiles, dtype="<u4")
    a_blocks, b_blocks = in_dim // 16, out_dim // 16
    if tiles.shape != (b_blocks, a_blocks, tile_dwords(k)):
        raise ValueError("tile shape does not match geometry/width")
    raw = np.ascontiguousarray(tiles).view(np.uint8).reshape(
        b_blocks, a_blocks, tile_dwords(k) * 4
    )
    swapped = np.ascontiguousarray(raw.transpose(1, 0, 2))
    return swapped.view("<i2").reshape(a_blocks, b_blocks, 2 * tile_dwords(k)).copy()


_ROW_ORDER = (0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)


@lru_cache(maxsize=1)
def _mul1_table_f32() -> np.ndarray:
    states = np.arange(65536, dtype=np.uint16)
    return decode_codebook(states, "mul1").astype(np.float32)


def decode_crucible_tiles(
    tiles: np.ndarray, in_dim: int, out_dim: int, k: int
) -> np.ndarray:
    """Decode Crucible-order tiles [B,A,T] U32 to a float32 [I,O] matrix."""
    tiles = np.asarray(tiles, dtype=np.uint32)
    a_blocks, b_blocks = in_dim // 16, out_dim // 16
    t_dwords = tile_dwords(k)
    if tiles.shape != (b_blocks, a_blocks, t_dwords):
        raise ValueError("crucible tile shape does not match geometry/width")
    bits = k_value(k)
    words = (
        np.ascontiguousarray(tiles)
        .astype("<u4", copy=False)
        .view("<u2")
        .reshape(b_blocks * a_blocks, 2 * t_dwords)
    )
    states = decode_tile_symbols(words, bits=bits)
    values = _mul1_table_f32()[states]
    decoded = np.empty_like(values)
    decoded[:, tensor_core_perm()] = values
    return (
        decoded.reshape(b_blocks, a_blocks, 16, 16)
        .transpose(1, 0, 2, 3)
        .reshape(a_blocks, b_blocks, 16, 16)
        .transpose(0, 2, 1, 3)
        .reshape(in_dim, out_dim)
        .astype(np.float32)
    )


def host_mul1_matvec(
    tiles: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    x: np.ndarray,
    in_dim: int,
    out_dim: int,
    k: int,
    bias: np.ndarray | None = None,
    round_bf16_output: bool = False,
    f16_rounding: bool = True,
) -> np.ndarray:
    """Bit-exact emulation of runtime/exl3_format.h HostMul1MatVec."""
    if not is_supported_exl3_k(k):
        raise ValueError(f"unsupported EXL3 width code {k}")
    if (in_dim % 128) or (out_dim % 128):
        raise ValueError("EXL3 dims must be multiples of 128")
    x_f = np.asarray(x, dtype=np.float32)
    suh_f = _as_f16_f32(suh)
    svh_f = _as_f16_f32(svh)
    if x_f.shape != (in_dim,):
        raise ValueError("x must have length in_dim")
    if suh_f.shape != (in_dim,) or svh_f.shape != (out_dim,):
        raise ValueError("scale vector lengths do not match geometry")
    xh = activation_transform(x_f, suh_f, f16_rounding=f16_rounding)
    weights = decode_crucible_tiles(tiles, in_dim, out_dim, k)
    acc = np.zeros(out_dim, dtype=np.float32)
    for a in range(in_dim // 16):
        base = 16 * a
        for r in _ROW_ORDER:
            row = base + r
            product = (weights[row] * xh[row]).astype(np.float32)
            acc = (acc + product).astype(np.float32)
    bias_f = None if bias is None else _as_f16_f32(bias)
    return output_epilogue(
        acc,
        svh_f,
        bias=bias_f,
        round_bf16_output=round_bf16_output,
    )


def load_safetensors_tensor(path: str | Path, name: str) -> np.ndarray:
    """Read one tensor from a safetensors file without loading the whole file."""
    dtypes = {"F16": "<f2", "I16": "<i2", "I32": "<i4", "U16": "<u2", "F32": "<f4"}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        if name not in header:
            raise KeyError(f"{name} not in {path}")
        info = header[name]
        if info["dtype"] not in dtypes:
            raise ValueError(f"unsupported safetensors dtype {info['dtype']}")
        begin, end = info["data_offsets"]
        f.seek(8 + header_len + begin)
        raw = f.read(end - begin)
        if len(raw) != end - begin:
            raise ValueError(f"short read for {name}")
    arr = np.frombuffer(raw, dtype=dtypes[info["dtype"]])
    return arr.reshape(tuple(info["shape"])) if info["shape"] else arr.reshape(())


# ---------------------------------------------------------------------------
# Host dispatch / split-K policy mirrors (runtime/exl3_format.h)
# ---------------------------------------------------------------------------


def exl3_decode_splits(
    in_dim: int, out_dim: int, rows: int, part_cap: int
) -> int:
    """Crucible DecodeSplits: K splits of one decode GEMV.

    part_cap is the FP32 partial buffer's float-element capacity (Crucible
    gpu_state.h exl3_part_a_cap), not bytes.
    """
    if in_dim <= 0 or out_dim <= 0 or rows <= 0 or part_cap == 0:
        return 1
    if (in_dim & 127) or (out_dim & 127):
        return 1
    n_blocks = out_dim >> 7
    n_chunks = in_dim >> 7
    if n_blocks >= 160:
        return 1
    min_chunks = 1 if n_blocks <= 6 else 2
    for cand in (20, 16, 10, 8, 5, 4, 2):
        if (
            n_chunks % cand == 0
            and n_chunks // cand >= min_chunks
            and n_blocks * cand <= 360
            and cand * rows * out_dim <= part_cap
        ):
            return cand
    return 1


def exl3_split_valid(in_dim: int, out_dim: int, splits: int) -> bool:
    """Dsv41VerifyExpertKernel requirement: span divisible by 8 row tiles."""
    if (
        in_dim <= 0
        or out_dim <= 0
        or splits <= 0
        or (in_dim & 127)
        or (out_dim & 127)
    ):
        return False
    a_tiles = in_dim >> 4
    if a_tiles % splits:
        return False
    span = a_tiles // splits
    return span >= 8 and (span & 7) == 0


def exl3_split_elements(splits: int, rows: int, out_dim: int) -> int:
    """Float elements required for one projection's split-K partial buffer."""
    return splits * rows * out_dim


def exl3_split_bytes(splits: int, rows: int, out_dim: int) -> int:
    return exl3_split_elements(splits, rows, out_dim) * 4


def dsv41_verify_splits(is_down: bool) -> int:
    return 2 if is_down else 4


def dsv41_moe_projection_splits(
    in_dim: int,
    out_dim: int,
    batch_slots: int,
    part_cap: int,
    is_down: bool,
) -> int:
    if in_dim <= 0 or out_dim <= 0 or batch_slots <= 0 or part_cap <= 0:
        return 1
    if (in_dim & 127) or (out_dim & 127):
        return 1
    n_chunks = in_dim >> 7
    for cand in ((2, 1) if is_down else (4, 2, 1)):
        if (
            n_chunks % cand == 0
            and n_chunks // cand >= 2
            and cand * batch_slots * out_dim <= part_cap
        ):
            return cand
    return 1


def dsv41_use_wide_moe(
    exact_mode: bool, fast_width: bool, rows: int, n_experts: int
) -> bool:
    return (
        not exact_mode
        and fast_width
        and 8 < rows < DSV41_PACKED_MIN_ROWS
        and n_experts <= DSV41_ROUTE_EXPERTS
    )


def dsv41_route_tile_capacity(
    slots: int, experts: int, height: int = DSV41_ROUTE_ROWS_SMALL
) -> int:
    active = min(slots, experts)
    return active + (slots - active) // height


def dsv41_moe_widths_detect(
    triples: list[tuple[int, int, int]]
) -> dict[str, int | bool]:
    """Mirror Dsv41MoeWidths::Detect; triples are (w1, w2, w3) width codes."""
    if not triples:
        return {"gate_up": 0, "down": 0, "up_mask": 0, "down_mask": 0}
    first_gu, first_dn = triples[0][0], triples[0][1]
    up_mask = 0
    down_mask = 0
    uniform = True
    supported = True
    for a, b, c in triples:
        if a <= 0 or b <= 0 or c <= 0:
            return {"gate_up": 0, "down": 0, "up_mask": 0, "down_mask": 0}
        uniform &= a == first_gu and c == first_gu and b == first_dn
        supported &= (
            is_supported_routed_width(a)
            and is_supported_routed_width(b)
            and is_supported_routed_width(c)
        )
        if supported:
            up_mask |= (1 << a) | (1 << c)
            down_mask |= 1 << b
    if not supported:
        return {"gate_up": 0, "down": 0, "up_mask": 0, "down_mask": 0}
    if uniform:
        return {
            "gate_up": first_gu,
            "down": first_dn,
            "up_mask": 0,
            "down_mask": 0,
        }
    return {
        "gate_up": first_gu,
        "down": first_dn,
        "up_mask": up_mask,
        "down_mask": down_mask,
    }
