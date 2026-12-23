#!/usr/bin/env python3
"""CPU-only tests for the EXL3 format oracle (Session S1 / M0).

No GPU, no model required. The real Mia layer-0 expert-0 check runs when
the source pack is present (set DS41_EXL3_MIA_ROOT to override the default
local path) and otherwise is skipped with a note.

Run: python3 tests/test_exl3_ref.py
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import exl3_ref as ref  # noqa: E402

failures: list[str] = []


def check(condition: bool, what: str) -> None:
    if not condition:
        failures.append(what)


def check_raises(fn, what: str) -> None:
    try:
        fn()
    except Exception:  # noqa: BLE001
        return
    failures.append(f"{what} did not raise")


def pack_symbols(symbols: np.ndarray, bits: float) -> np.ndarray:
    widths = np.full(256, int(bits)) + (
        np.arange(256) % 2 if bits % 1 else 0
    )
    stream = "".join(
        format(int(s), f"0{int(w)}b") for s, w in zip(symbols, widths)
    )
    words = np.array(
        [int(stream[i : i + 32], 2) for i in range(0, len(stream), 32)],
        dtype="<u4",
    )
    return words.view("<i2")


def ring_state(words: np.ndarray, k_bits: float, i: int) -> int:
    """Independent literal bit-ring state at symbol i (256*K bit ring)."""
    nwords = words.size
    nbits = nwords * 32
    widths = np.full(256, int(k_bits)) + (
        np.arange(256) % 2 if k_bits % 1 else 0
    )
    end = int(np.sum(widths[: i + 1]))
    bits = []
    for m in range(16):
        x = (end - 16 + m) % nbits
        word = int(words[x // 32]) & 0xFFFFFFFF
        bits.append((word >> (31 - (x % 32))) & 1)
    state = 0
    for bit in bits:
        state = (state << 1) | bit
    return state


def fnv1a64_bytes(data: bytes) -> int:
    h = 1469598103934665603
    for byte in data:
        h ^= byte
        h = (h * 1099511628211) & ((1 << 64) - 1)
    return h


def test_mul1_codebook_exhaustive():
    states = np.arange(65536, dtype=np.uint16)
    got = ref.decode_codebook(states, "mul1")
    check(got.dtype == np.float16, "mul1 codebook returns fp16")
    inv = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]
    bias = struct.unpack("<e", struct.pack("<H", 0xC931))[0]
    expected = np.empty(65536, dtype=np.float16)
    for state in range(65536):
        p = (state * ref.MUL1) & 0xFFFFFFFF
        byte_sum = sum((p >> shift) & 255 for shift in (0, 8, 16, 24))
        value = (1024 + byte_sum) * inv + bias
        expected[state] = np.float16(value)
    check(
        np.array_equal(got.view(np.uint16), expected.view(np.uint16)),
        "mul1 exhaustive 65,536 states match scalar bitcast oracle",
    )
    # Golden checksum shared with tests/exl3_format_test.cpp: hash the
    # actual decoded half bit patterns, not the state numbers.
    digest = fnv1a64_bytes(got.view("<u2").tobytes())
    check(digest == 0xD2F0598DF9B1F4F1, "mul1 codebook C++/Python checksum")
    check(int(got[0].view(np.uint16)) == 0xC2E8, "mul1 state 0 value")
    check(int(got[65535].view(np.uint16)) == 0xB936, "mul1 state 65535 value")
    check(ref.codebook_of(0x83DCD12D) == "mul1", "marker 0x83DCD12D is mul1")
    check(ref.codebook_of(-2082680531) == "mul1", "signed marker accepted")
    check(ref.codebook_of(0x00DCD12D) == "mul24", "mul24 value parsed for reference")
    check_raises(lambda: ref.codebook_of(0x12345678), "unknown marker rejected")
    ref.require_mul1_marker(0x83DCD12D)
    check_raises(
        lambda: ref.require_mul1_marker(0x00DCD12D),
        "mul24 marker rejected fail-closed",
    )
    for code, words in ((1, 16), (2, 32), (3, 48), (4, 64), (5, 80),
                        (6, 96), (7, 112), (8, 128), (15, 24), (25, 40),
                        (35, 56), (45, 72), (55, 88), (65, 104)):
        check(ref.width_code_from_trellis_words(words) == code,
              f"width code from {words} words")
        check(ref.is_supported_exl3_k(code), f"width code {code} supported")
    check(ref.width_code_from_trellis_words(17) == 0, "invalid trellis words")
    check(ref.is_supported_routed_width(25), "routed width 2.5 supported")
    check(not ref.is_supported_routed_width(3), "K=3 not an expert width")


def test_state_extraction_tile_boundaries():
    rng = np.random.default_rng(20261222)
    for k_bits in (1.0, 1.5, 2.0, 2.5):
        code = {1.0: 1, 1.5: 15, 2.0: 2, 2.5: 25}[k_bits]
        t_dwords = ref.tile_dwords(code)
        for trial in range(8):
            if trial == 0:
                words32 = np.full(t_dwords, 0xFFFFFFFF, dtype="<u4")
            elif trial == 1:
                words32 = np.zeros(t_dwords, dtype="<u4")
            else:
                words32 = rng.integers(
                    0, 1 << 32, size=t_dwords, dtype=np.uint32
                ).astype("<u4")
            words16 = words32.view("<u2")
            got = ref.decode_tile_symbols(words16, bits=k_bits)
            expected = np.array(
                [ring_state(words32, k_bits, i) for i in range(256)],
                dtype=np.uint16,
            )
            check(
                np.array_equal(got, expected),
                f"decode_tile_symbols K={k_bits} trial {trial}",
            )

        # Every lane window covers positions 8*lane .. 8*lane+7 and every
        # one of the 256 positions across the 32 lanes.
        covered = set()
        for tile_trial in range(6):
            words32 = rng.integers(
                0, 1 << 32, size=t_dwords, dtype=np.uint32
            ).astype("<u4")
            if tile_trial == 0:
                words32[:] = 0xFFFFFFFF
            for lane in range(32):
                win = ref.lane_window_for_test(code, lane)
                w0 = int(words32[win[0]])
                w1 = int(words32[(win[0] + 1) % t_dwords])
                w2 = int(words32[(win[0] + 2) % t_dwords])
                st = ref.lane_states_for_test(code, w0, w1, w2, win[1])
                for j in range(8):
                    pos = lane * 8 + j
                    covered.add(pos)
                    check(
                        (int(st[j]) & 0xFFFF)
                        == ring_state(words32, k_bits, pos),
                        f"lane state K={k_bits} pos={pos}",
                    )
        check(covered == set(range(256)), f"all 256 positions covered K={k_bits}")


def test_tile_repack_and_permutation():
    perm = ref.tensor_core_perm()
    check(len(np.unique(perm)) == 256, "tile permutation is bijective")
    for t in range(256):
        row = 2 * ((t // 8) % 4) + (t % 2) + 8 * (((t % 8) >> 1) & 1)
        col = (t // 8) // 4 + 8 * ((t % 8) >> 2)
        check(perm[t] == row * 16 + col, f"tile permutation position {t}")
    check(int(perm[0]) == 0, "tile position 0 maps to (0,0)")
    check(int(perm[7]) == 9 * 16 + 8, "tile position 7 maps to (9,8)")
    check(int(perm[255]) == 15 * 16 + 15, "tile position 255 maps to (15,15)")

    rng = np.random.default_rng(7)
    for k in (1, 15, 2, 25):
        in_dim, out_dim = 256, 384
        a_blocks, b_blocks = in_dim // 16, out_dim // 16
        words = 2 * ref.tile_dwords(k)
        trellis = rng.integers(
            -32768, 32767, size=(a_blocks, b_blocks, words), dtype=np.int16
        )
        tiles = ref.repack_trellis_to_crucible(trellis, k)
        check(
            tiles.shape == (b_blocks, a_blocks, ref.tile_dwords(k)),
            f"repack shape K={k}",
        )
        # Explicit tile coordinate check: source (a,b) -> dst (b,a).
        for a, b in [(0, 0), (1, 2), (a_blocks - 1, b_blocks - 1)]:
            src_tile = trellis[a, b].astype("<u2").tobytes()
            dst_tile = (
                tiles[b, a].astype("<u4").tobytes()
            )
            check(src_tile == dst_tile, f"repack tile order K={k} ({a},{b})")
        back = ref.unpack_crucible_tiles(tiles, in_dim, out_dim, k)
        check(np.array_equal(back, trellis), f"repack round-trip K={k}")
        decoded = ref.decode_crucible_tiles(tiles, in_dim, out_dim, k)
        stored = {
            "trellis": trellis,
            "suh": np.ones(in_dim, dtype=np.float16),
            "svh": np.ones(out_dim, dtype=np.float16),
            "mul1": np.array(-2082680531, dtype=np.int32),
        }
        inner = ref.reconstruct_inner(stored)
        check(
            np.array_equal(decoded, inner.astype(np.float32)),
            f"crucible tile decode matches reconstruct_inner K={k}",
        )


def test_hadamard_scaling_and_bias():
    delta = np.zeros(128, dtype=np.float32)
    delta[0] = 1.0
    out = ref.host_wht128(delta)
    check(np.all(out == ref.HAD_SCALE), "WHT128 delta gives constant 1/sqrt(128)")
    rng = np.random.default_rng(13)
    x = rng.normal(size=256).astype(np.float32)
    got = ref.host_wht128(x)
    want = ref.hadamard_kernel(x).astype(np.float32)
    check(np.array_equal(got, want), "host_wht128 matches hadamard_kernel fp32")
    check(
        np.allclose(ref.host_wht128(got), x, atol=2e-5),
        "WHT128 is its own inverse",
    )

    # Hadamard-128 block diagonal, no full-dimension mixing across blocks.
    block0 = np.zeros(256, dtype=np.float32)
    block0[0] = 1.0
    result = ref.host_wht128(block0)
    check(np.all(result[:128] == ref.HAD_SCALE), "block 0 transform")
    check(np.all(result[128:] == 0.0), "block 1 untouched")

    # Activation transform rounding contract and suh/svh scales.
    suh = rng.uniform(0.25, 1.25, size=256).astype(np.float16)
    suh[7] = np.float16(-0.75)
    x = rng.normal(size=256).astype(np.float32)
    xh = ref.activation_transform(x, suh, f16_rounding=True)
    check(np.all(xh == ref.round_f16(xh)), "activation xh is half-rounded")
    check(
        np.array_equal(
            xh.astype(np.float16),
            ref.hadamard_kernel(
                ref.round_f16(x).astype(np.float16), pre_scale=suh
            ),
        ),
        "activation transform matches Crucible hadamard_kernel pre_scale",
    )
    xh32 = ref.activation_transform(x, suh, f16_rounding=False)
    check(not np.array_equal(xh32, xh), "FP32 activation transform differs")

    svh = rng.uniform(-1.0, 1.0, size=256).astype(np.float16)
    partial = rng.normal(size=256).astype(np.float32)
    y = ref.output_epilogue(partial, svh)
    y_had = ref.hadamard_kernel(partial, post_scale=svh).astype(np.float32)
    check(np.array_equal(y, y_had), "output epilogue svh scaling")
    zero_bias = np.zeros(256, dtype=np.float16)
    check(
        np.array_equal(y, ref.output_epilogue(partial, svh, bias=zero_bias)),
        "zero bias is bias-free",
    )
    biased = ref.output_epilogue(partial, svh, bias=np.ones(256))
    check(np.allclose(biased, y + 1.0, atol=1e-6), "bias adds after svh")

    # Tiny matrix reconstruct: scaling/sign vectors are applied verbatim.
    rng = np.random.default_rng(21)
    k = 15
    in_dim = out_dim = 128
    words = 2 * ref.tile_dwords(k)
    trellis = rng.integers(
        -32768, 32767, size=(8, 8, words), dtype=np.int16
    )
    suh1 = np.linspace(-1.0, 1.0, in_dim, dtype=np.float16)
    svh1 = np.linspace(1.0, -1.0, out_dim, dtype=np.float16)
    stored = {
        "trellis": trellis,
        "suh": suh1,
        "svh": svh1,
        "mul1": np.array(-2082680531, dtype=np.int32),
    }
    reconstructed = ref.reconstruct(stored)
    check(reconstructed.shape == (in_dim, out_dim), "reconstruct shape")
    check(np.all(np.isfinite(reconstructed)), "reconstruct finite")
    inner = ref.reconstruct_inner(stored).astype(np.float32)
    left = ref.hadamard_kernel(inner.reshape(in_dim, 1, 128)).reshape(in_dim, out_dim)
    # scalings by suh/svh must be present (zeroing svh zeroes output)
    zero_svh = dict(stored, svh=np.zeros(out_dim, dtype=np.float16))
    check(np.all(ref.reconstruct(zero_svh) == 0), "svh zeroes output")
    zero_suh = dict(stored, suh=np.zeros(in_dim, dtype=np.float16))
    check(np.all(ref.reconstruct(zero_suh) == 0), "suh zeroes output")
    _ = left


def test_fp32_bf16_rounding_oracles():
    # BF16 round-to-nearest-even bit behavior.
    values = np.array(
        [
            1.0,
            1.0 + 2.0**-8,  # tie -> even down? mantissa tie 0 -> stays 1.0
            1.0 + 3.0 * 2.0**-8,  # tie odd -> up
            -1.0 - 2.0**-8,
            3.1415927,
            np.inf,
            -np.inf,
        ],
        dtype=np.float32,
    )
    got = ref.round_bf16(values)
    expected_bits = []
    for v in values:
        bits = int(np.float32(v).view(np.uint32))
        if (bits & 0x7FFFFFFF) > 0x7F800000:
            out = (bits | 0x00400000) & 0xFFFF0000
        else:
            bias = 0x7FFF + ((bits >> 16) & 1)
            out = (bits + bias) & 0xFFFF0000
        expected_bits.append(out)
    check(
        np.array_equal(got.view(np.uint32), np.array(expected_bits, dtype=np.uint32)),
        "round_bf16 matches bit-level Dsv41RoundBf16",
    )
    check(float(got[0]) == 1.0, "bf16 1.0")
    check(float(got[1]) == 1.0, "bf16 tie to even stays")
    check(float(got[2]) == 1.0 + 4.0 * 2.0**-8, "bf16 tie odd rounds up")
    check(np.isnan(ref.round_bf16(np.array([np.float32(np.nan)]))[0]), "bf16 NaN stays NaN")
    check(
        np.array_equal(ref.round_f16(np.float32(1.0 + 2.0**-11)), np.float32(1.0)),
        "fp16 tie-to-even",
    )

    # Output epilogue rounding toggle.
    rng = np.random.default_rng(31)
    partial = rng.normal(size=128).astype(np.float32)
    svh = rng.uniform(0.5, 1.5, size=128).astype(np.float16)
    y_f32 = ref.output_epilogue(partial, svh, round_bf16_output=False)
    y_bf16 = ref.output_epilogue(partial, svh, round_bf16_output=True)
    check(np.array_equal(y_bf16, ref.round_bf16(y_f32)), "output bf16 toggle")
    check(not np.array_equal(y_bf16, y_f32), "bf16 epilogue actually rounds")
    # Split-K reduction order is explicit (ascending split index).
    splits = np.stack([partial, np.zeros_like(partial), partial * 0.25])
    y_split = ref.output_epilogue(splits, svh)
    summed = partial + partial * 0.25
    y_sum = ref.output_epilogue(summed, svh)
    check(
        np.allclose(y_split, y_sum, atol=1e-5),
        "split-K reduction is additive",
    )

    # SwiGLU clamp + route weight + BF16 toggle.
    gate = np.array([-2.0, 0.5, 12.0, 4.0], dtype=np.float32)
    up = np.array([1.0, -12.0, 2.0, -4.0], dtype=np.float32)
    route = np.array([1.0, 0.5, 0.25, 2.0], dtype=np.float32)
    s_f32 = ref.swiglu_oracle(gate, up, route, limit=10.0)
    s_bf16 = ref.swiglu_oracle(gate, up, route, limit=10.0, round_bf16_output=True)
    check(np.array_equal(s_bf16, ref.round_bf16(s_f32)), "swiglu bf16 toggle")
    check(np.all(np.isfinite(s_f32)) and np.any(s_f32 != 0), "swiglu finite/nonzero")
    # up clamped to [-10,10] and gate capped at 10
    expect = np.float32(10.0) / (np.float32(1.0) + np.exp(np.float32(-10.0))) * np.float32(2.0)
    check(
        np.isclose(s_f32[2], route[2] * expect, rtol=1e-6),
        "swiglu asym clamp limit",
    )


def test_split_k_and_host_dispatch_policy():
    H, I = ref.DSV41_EXL3_HIDDEN, ref.DSV41_EXL3_INTER
    # Generic DecodeSplits policy (dense/host dispatch). part_cap is float
    # elements; byte helpers multiply by sizeof(float) = 4.
    big = 1 << 40
    check(ref.exl3_decode_splits(H, I, 1, big) == 20, "max up split is 20")
    check(ref.exl3_decode_splits(I, H, 1, big) == 2, "max down split is 2")
    check(ref.exl3_decode_splits(H, I, 1, 0) == 1, "zero scratch forces split 1")
    check(ref.exl3_decode_splits(H, I, 1, 100) == 1, "tiny scratch forces split 1")
    up20 = ref.exl3_split_elements(20, 1, I)
    check(up20 == 20 * 1 * I, "up split scratch elements")
    check(ref.exl3_split_bytes(20, 1, I) == 20 * 1 * I * 4, "up split scratch bytes")
    check(ref.exl3_decode_splits(H, I, 1, up20) == 20, "exact cap accepts 20")
    check(ref.exl3_decode_splits(H, I, 1, up20 - 1) == 10, "one element under drops to 10")
    dn2 = ref.exl3_split_elements(2, 6, H)
    check(ref.exl3_decode_splits(I, H, 6, dn2) == 2, "exact cap accepts 2")
    check(ref.exl3_decode_splits(I, H, 6, dn2 - 1) == 1, "under cap down split 1")
    # Verify split layout validity for both projection shapes.
    check(ref.exl3_split_valid(H, I, 4), "up verify split 4 valid")
    check(ref.exl3_split_valid(H, I, 5), "up split 5 valid (64/8)")
    check(not ref.exl3_split_valid(H, I, 3), "up split 3 does not divide 320")
    check(not ref.exl3_split_valid(H, I, 16), "up split 16 leaves span 20 not /8")
    check(ref.exl3_split_valid(I, H, 2), "down verify split 2 valid")
    check(not ref.exl3_split_valid(I, H, 4), "down split 4 leaves span 36 not /8")
    check(ref.exl3_split_valid(I, H, 3), "down split 3 valid (48/8)")
    check(not ref.exl3_split_valid(H, I, 0), "split 0 invalid")
    check(not ref.exl3_split_valid(100, I, 1), "unaligned in_dim invalid")
    check(ref.dsv41_verify_splits(False) == 4, "verify up split fixed 4")
    check(ref.dsv41_verify_splits(True) == 2, "verify down split fixed 2")
    check(ref.DSV41_VERIFY_MAX_ROWS == 6, "verify bucket cap 6")
    check(ref.DSV41_MULTI_ROW_MAX_SLOTS == 8, "multi-row bucket cap 8")

    # MoE chunking loops: up {4,2,1}, down {2,1}.
    slots = 6
    up_cap4 = ref.exl3_split_elements(4, slots, I)
    check(
        ref.dsv41_moe_projection_splits(H, I, slots, big, False) == 4,
        "MoE up chooses 4 with ample cap",
    )
    check(
        ref.dsv41_moe_projection_splits(H, I, slots, up_cap4 - 1, False) == 2,
        "MoE up drops to 2 one element under 4",
    )
    check(
        ref.dsv41_moe_projection_splits(
            H, I, slots, ref.exl3_split_elements(2, slots, I) - 1, False
        )
        == 1,
        "MoE up drops to 1 under 2",
    )
    dn_cap2 = ref.exl3_split_elements(2, slots, H)
    check(
        ref.dsv41_moe_projection_splits(I, H, slots, dn_cap2, True) == 2,
        "MoE down chooses 2",
    )
    check(
        ref.dsv41_moe_projection_splits(I, H, slots, dn_cap2 - 1, True) == 1,
        "MoE down drops to 1",
    )
    check(
        ref.dsv41_moe_projection_splits(H, I, 0, big, False) == 1,
        "zero batch slots falls back to 1",
    )
    # Scratch boundaries for both shapes.
    check(ref.exl3_split_bytes(20, 1, I) == 20 * 2304 * 4, "up max scratch bytes")
    check(ref.exl3_split_bytes(2, 1, H) == 2 * 5120 * 4, "down max scratch bytes")

    # Mixed-K layer detection and masks.
    uniform = ref.dsv41_moe_widths_detect([(15, 15, 15)] * 4)
    check(
        uniform == {"gate_up": 15, "down": 15, "up_mask": 0, "down_mask": 0},
        "uniform width detection",
    )
    mixed = ref.dsv41_moe_widths_detect(
        [(15, 25, 15), (15, 2, 15), (2, 25, 2)]
    )
    check(mixed["gate_up"] == 15 and mixed["down"] == 25, "mixed base widths")
    check(
        mixed["up_mask"] == ((1 << 15) | (1 << 2)),
        "mixed up mask includes gate/up widths",
    )
    check(
        mixed["down_mask"] == ((1 << 25) | (1 << 2)),
        "mixed down mask includes down widths",
    )
    check(
        ref.dsv41_moe_widths_detect([(15, 15, 15), (3, 15, 3)])["gate_up"] == 0,
        "unsupported width fails closed",
    )
    check(
        ref.dsv41_moe_widths_detect([(3, 3, 3)] * 4)
        == {"gate_up": 0, "down": 0, "up_mask": 0, "down_mask": 0},
        "uniform unsupported width fails closed",
    )
    check(
        ref.dsv41_moe_widths_detect([])["gate_up"] == 0,
        "empty expert set fails closed",
    )
    # Wide MoE rows 9..63 and grouped/route policy boundaries.
    check(not ref.dsv41_use_wide_moe(False, True, 8, 384), "row 8 not wide MoE")
    check(ref.dsv41_use_wide_moe(False, True, 9, 384), "row 9 wide MoE")
    check(ref.dsv41_use_wide_moe(False, True, 63, 384), "row 63 wide MoE")
    check(not ref.dsv41_use_wide_moe(False, True, 64, 384), "row 64 leaves wide MoE")
    check(not ref.dsv41_use_wide_moe(True, True, 12, 384), "exact mode disables wide")
    check(
        ref.dsv41_route_tile_capacity(10, 384) == 10,
        "route capacity short list",
    )
    check(
        ref.dsv41_route_tile_capacity(384, 384) == 384,
        "route capacity one row each",
    )


def test_synthetic_matvec_all_widths():
    rng = np.random.default_rng(41)
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 15, 25, 35, 45, 55, 65):
        in_dim, out_dim = 128, 256
        words = 2 * ref.tile_dwords(k)
        trellis = rng.integers(
            -32768, 32767, size=(in_dim // 16, out_dim // 16, words), dtype=np.int16
        )
        tiles = ref.repack_trellis_to_crucible(trellis, k)
        suh = rng.uniform(-0.5, 0.5, size=in_dim).astype(np.float16)
        svh = rng.uniform(-0.5, 0.5, size=out_dim).astype(np.float16)
        x = rng.normal(size=in_dim).astype(np.float32)
        y = ref.host_mul1_matvec(tiles, suh, svh, x, in_dim, out_dim, k)
        stored = {
            "trellis": trellis,
            "suh": suh,
            "svh": svh,
            "mul1": np.array(-2082680531, dtype=np.int32),
        }
        y_ref = ref.matvec(x.astype(np.float16), stored, out_dtype=np.float32)
        check(y.shape == (out_dim,), f"matvec shape K={k}")
        check(
            np.max(np.abs(y - y_ref)) < 2e-4,
            f"synthetic matvec matches portable oracle K={k}",
        )
        # BF16 output toggle is exactly the rounded FP32 output.
        y_bf16 = ref.host_mul1_matvec(
            tiles, suh, svh, x, in_dim, out_dim, k, round_bf16_output=True
        )
        check(
            np.array_equal(y_bf16, ref.round_bf16(y)),
            f"matvec bf16 output toggle K={k}",
        )
        # Bias is post-transform: zero bias equals bias-free.
        y_bias0 = ref.host_mul1_matvec(
            tiles, suh, svh, x, in_dim, out_dim, k, bias=np.zeros(out_dim, dtype=np.float16)
        )
        check(np.array_equal(y, y_bias0), f"matvec zero bias K={k}")
        # Invalid K/dims fail closed.
        check_raises(
            lambda: ref.host_mul1_matvec(tiles, suh, svh, x, in_dim, out_dim, 9),
            "matvec rejects unsupported K=9",
        )


MIA_EXPECTED = {
    "w1": (
        15,
        (320, 144, 24),
        0x5EBD53835EF2B67F,
        (0xBFDC830C, 0x3EC1E361, 0x3E25F925, 0xBF8C840B),
    ),
    "w2": (
        25,
        (144, 320, 40),
        0xF9637041398EEB1D,
        (0x3F928D62, 0x3E5513FE, 0x3F20F73F, 0x3EFCB99D),
    ),
    "w3": (
        15,
        (320, 144, 24),
        0x13497446F115F0D3,
        (0xBF9E4579, 0xBF8DB391, 0x3FA57F02, 0xBFE8A804),
    ),
}


def test_real_mia_layer0_expert0():
    root = Path(
        os.environ.get("DS41_EXL3_MIA_ROOT", "/opt/models/deepriver/mia-1214-exl3-155")
    )
    shard = root / "routed-00.safetensors"
    if not shard.is_file():
        print("note: Mia source pack absent; real layer-0 expert-0 test skipped")
        return
    for projection, in_dim, out_dim in (
        ("w1", 5120, 2304),
        ("w2", 2304, 5120),
        ("w3", 5120, 2304),
    ):
        prefix = f"layers.0.ffn.experts.0.{projection}"
        trellis = ref.load_safetensors_tensor(shard, prefix + ".trellis")
        suh = ref.load_safetensors_tensor(shard, prefix + ".suh")
        svh = ref.load_safetensors_tensor(shard, prefix + ".svh")
        marker = ref.load_safetensors_tensor(shard, prefix + ".mul1")
        expected_k, expected_shape, expected_hash, expected_first = MIA_EXPECTED[projection]
        check(tuple(trellis.shape) == expected_shape, f"Mia {projection} shape")
        check(
            int(marker) & 0xFFFFFFFF == ref.MUL1,
            f"Mia {projection} mul1 marker",
        )
        ref.require_mul1_marker(int(marker))
        k = ref.width_code_from_trellis_words(trellis.shape[-1])
        check(k == expected_k, f"Mia {projection} K code {expected_k}")
        check(suh.shape == (in_dim,) and svh.shape == (out_dim,), f"Mia {projection} scale shapes")
        check(suh.dtype == np.float16 and svh.dtype == np.float16, f"Mia {projection} f16 scales")
        tiles = ref.repack_trellis_to_crucible(trellis, k)
        x = np.array(
            [((i * 37 + 11) % 257 - 128) / 64.0 for i in range(in_dim)],
            dtype=np.float32,
        )
        y = ref.host_mul1_matvec(tiles, suh, svh, x, in_dim, out_dim, k)
        digest = fnv1a64_bytes(y.astype("<f4").tobytes())
        check(
            digest == expected_hash,
            f"Mia {projection} host matvec hash (got {digest:#x})",
        )
        first = tuple(int(v) for v in y[:4].view(np.uint32))
        check(first == expected_first, f"Mia {projection} first output bits")
        stored = {
            "trellis": trellis,
            "suh": suh,
            "svh": svh,
            "mul1": marker,
        }
        y_portable = ref.matvec(x.astype(np.float16), stored, out_dtype=np.float32)
        max_abs = float(np.max(np.abs(y - y_portable)))
        check(
            max_abs < 5e-3,
            f"Mia {projection} host vs portable matvec tolerance ({max_abs:g})",
        )


def main():
    tests = [
        test_mul1_codebook_exhaustive,
        test_state_extraction_tile_boundaries,
        test_tile_repack_and_permutation,
        test_hadamard_scaling_and_bias,
        test_fp32_bf16_rounding_oracles,
        test_split_k_and_host_dispatch_policy,
        test_synthetic_matvec_all_widths,
        test_real_mia_layer0_expert0,
    ]
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{test.__name__} raised {type(exc).__name__}: {exc}")
    if failures:
        for failure in failures:
            print(f"FAIL  {failure}")
        print(f"{len(failures)} failure(s)")
        return 1
    print("exl3_ref tests: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
