"""Reference-like complex operator metadata and a 950PR roofline lower bound.

The existing single-tile AIV/AIC model is calibrated on 128x128x64 probes.
Large fused operators reuse A across N tiles and B across M tiles, so summing
the small-tile probe cost over every 128x128x64 block overestimates them by a
large factor.  The helper below therefore exposes only a transparent hardware
lower bound based on the same pr9579.json peak compute and HBM bandwidth.
It is deliberately labelled as a lower bound, not as a cycle-level MultiSim
prediction.
"""


CASES = {
    "mha_bhsd": {
        "label": "MHA BHSD",
        "shape": "B=1, H=32, Q=256, KV=256, D=64",
        "reference_case": "MHA BHSD",
        "flops": 4 * 32 * 256 * 256 * 64,
        "bytes": 2 * 1 * 32 * (256 + 2 * 256 + 256) * 64,
        "flops_note": "QK^T + PV",
        "bytes_note": "Q/K/V/O minimum",
    },
    "mha_bshd": {
        "label": "MHA BSHD",
        "shape": "B=1, H=32, S=256, D=128",
        "reference_case": "MHA BSHD",
        "flops": 4 * 1 * 32 * 256 * 256 * 128,
        "bytes": 2 * 1 * 32 * (256 + 2 * 256 + 256) * 128,
        "flops_note": "QK^T + PV",
        "bytes_note": "Q/K/V/O minimum",
    },
    "mha_inference": {
        "label": "MHA inference",
        "shape": "B=1, H=32, Q=128, KV=2048, D=128",
        "reference_case": "MHA inference PPU",
        "flops": 4 * 1 * 32 * 128 * 2048 * 128,
        "bytes": 2 * (
            1 * 32 * 128 * 128
            + 2 * 1 * 32 * 2048 * 128
            + 1 * 32 * 128 * 128
        ),
        "flops_note": "QK^T + PV; reference also has split/combine",
        "bytes_note": "Q/K/V/O minimum",
    },
    "gqa_fwd_bshd": {
        "label": "GQA forward",
        "shape": "B=1, Hq=16, Hkv=1, S=1024, D=128",
        "reference_case": "GQA forward BSHD",
        "flops": 4 * 1 * 16 * 1024 * 1024 * 128,
        "bytes": 2 * 1 * (
            16 * 1024 * 128 + 2 * 1 * 1024 * 128 + 16 * 1024 * 128
        ),
        "flops_note": "QK^T + PV",
        "bytes_note": "Q/K/V/O minimum",
    },
    "gqa_decode": {
        "label": "GQA decode",
        "shape": "B=1, Hq=32, Hkv=8, Q=1, KV=8192, D=128",
        "reference_case": "gqa decode ppu",
        "flops": 4 * 1 * 32 * 1 * 8192 * 128,
        "bytes": 2 * (
            1 * 32 * 1 * 128
            + 2 * 1 * 8 * 8192 * 128
            + 1 * 32 * 1 * 128
        ),
        "flops_note": "QK^T + PV",
        "bytes_note": "Q/K/V/O minimum",
    },
    "attn_sink": {
        "label": "Attention Sink",
        "shape": "B=1, H=32, Q=256, KV=256, D=128, causal=true",
        "reference_case": "Attention Sink forward",
        "flops": 4 * 1 * 32 * (256 * 257 // 2) * 128,
        "bytes": 2 * 1 * 32 * (256 + 2 * 256 + 256) * 128,
        "flops_note": "causal QK^T + PV valid pairs; sink logit is one extra softmax column",
        "bytes_note": "Q/K/V/O minimum",
    },
    "attn_sink_window": {
        "label": "Attention Sink · window 128",
        "shape": "B=1, H=32, Q=256, KV=256, D=128, window=128",
        "reference_case": "Attention Sink forward · window 128",
        "flops": 4 * 1 * 32 * (128 * 129 // 2 + 128 * 128) * 128,
        "bytes": 2 * 1 * 32 * (256 + 2 * 256 + 256) * 128,
        "flops_note": "causal 128-key-window valid pairs",
        "bytes_note": "Q/K/V/O minimum",
    },
    "mhc_pre": {
        "label": "mHC pre",
        "shape": "T=2048, hidden=4096, hc=4, sinkhorn=10",
        "reference_case": "mHC pre",
        "flops": (
            2 * 2048 * (4 * 4096) * (4 * 4 + 2 * 4)
            + 2 * 2048 * (4 * 4096)
            + 2 * 2048 * 4096
            + 10 * 2 * 2048 * 16
        ),
        "bytes": (
            2 * 2048 * 4 * 4096
            + 4 * (4 * 4 + 2 * 4) * (4 * 4096)
            + 2 * 2048 * 4096
        ),
        "flops_note": "mHC GEMM + sqrsum + mix + Sinkhorn",
        "bytes_note": "x + phi + h_in minimum",
    },
    "mhc_post": {
        "label": "mHC post",
        "shape": "T=4096, hidden=2560, hc=4",
        "reference_case": "mHC post",
        "flops": 2 * 4096 * 4 * 4 * 2560 + 2 * 4096 * 2560,
        "bytes": (
            2 * 4096 * 4 * 2560
            + 4 * 4096 * 16
            + 2 * 4096 * 4 * 2560
            + 4 * 4096 * 4
            + 2 * 4096 * 2560
        ),
        "flops_note": "residual mix + output gate",
        "bytes_note": "x/h_out/y/h_res/h_post minimum",
    },
    "mhc_sinkhorn": {
        "label": "mHC Sinkhorn",
        "shape": "T=2048, hc=4, iters=10",
        "reference_case": "mHC pre (Sinkhorn component)",
        "flops": 10 * 2 * 2048 * 16,
        "bytes": 10 * 4 * 2048 * 16,
        "flops_note": "row/column normalisation",
        "bytes_note": "10 iterations",
    },
    "routed_moe": {
        "label": "routed MoE",
        "shape": "tokens=1024, H=1024, expert=256, experts=8, topk=4 (pre-routed 8×512)",
        "reference_case": "routed MoE",
        "flops": 3 * 2 * 4096 * 1024 * 256,
        "bytes": (
            2 * 4096 * 1024
            + 3 * 2 * 8 * 1024 * 256
            + 2 * 4096 * 256
            + 2 * 4096 * 1024
        ),
        "flops_note": "gate + up + down for 4096 routed rows",
        "bytes_note": "x + expert weights + one intermediate + output",
    },
    "splitk_gemm": {
        "label": "split-K GEMM",
        "shape": "M=N=K=4096, split_k=4",
        "reference_case": "split-K GEMM",
        "flops": 2 * 4096 ** 3,
        "bytes": (
            2 * (4096 * 4096 + 4096 * 4096)
            + 4 * (4096 * 4096 * 2)
            + 4 * (4096 * 4096 * 2)
            + 4096 * 4096 * 2
        ),
        "flops_note": "four partial GEMMs",
        "bytes_note": "A/B + 4 partial write/read + output",
    },
    "swiglu_mlp": {
        "label": "SwiGLU MLP",
        "shape": "T=1024, H=1024, I=4096",
        "reference_case": "reference-like gated MLP",
        "flops": 6 * 1024 * 1024 * 4096,
        "bytes": (
            2 * 1024 * 1024
            + 2 * 3 * 4096 * 1024
            + 2 * 2 * 1024 * 4096
            + 2 * 1024 * 1024
        ),
        "flops_note": "gate + up + down",
        "bytes_note": "x + weights + gate/up + output",
    },
}


def peak_flops(c):
    # 28 AIC, one 16x16x16 FP16 fractal per cycle per AIC.
    return c["groups"] * 8192 * c["mhz"] * 1e6 / max(1, c.get("mmad_cycles_per_fractal", 1))


def roofline(c, case):
    """Return the compute/memory lower bound in microseconds."""
    meta = CASES[case]
    compute_us = meta["flops"] / peak_flops(c) * 1e6
    memory_us = meta["bytes"] / (c["hbm_GBs"] * 1e9) * 1e6
    launch_us = c["launch_ns"] / 1000.0
    return {
        "compute_us": compute_us,
        "memory_us": memory_us,
        "launch_us": launch_us,
        "roofline_us": max(compute_us, memory_us) + launch_us,
    }
