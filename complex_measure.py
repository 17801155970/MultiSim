#!/usr/bin/env python3
"""Measure reference-like complex operators on 950PR with torch_npu."""
import csv
import math
import statistics
import sys

import torch
import torch_npu


DEVICE = "npu:2"
SAMPLES = 21
WARMUP = 10


def measure(fn):
    for _ in range(WARMUP):
        fn()
    torch.npu.synchronize()
    out = []
    for _ in range(SAMPLES):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        torch.npu.synchronize()
        out.append(start.elapsed_time(end) * 1000.0)
    if isinstance(result, tuple):
        tensor = result[0]
    else:
        tensor = result
    finite = bool(torch.isfinite(tensor).all().item())
    return out, finite


def main():
    torch.npu.set_device(DEVICE)
    torch.manual_seed(9579)
    rows = []

    def add(op, shape, samples, finite):
        print(f"{op}: mean={statistics.mean(samples):.3f} us "
              f"median={statistics.median(samples):.3f} xs={samples} finite={finite}",
              file=sys.stderr)
        for i, value in enumerate(samples):
            rows.append({"op": op, "shape": shape, "sample": i, "us": f"{value:.6f}"})

    # MHA BHSD: reference case example_mha_fwd_bhsd.
    h, q, kv, d = 32, 256, 256, 64
    q_t = torch.randn(1, h, q, d, dtype=torch.float16, device=DEVICE)
    k_t = torch.randn(1, h, kv, d, dtype=torch.float16, device=DEVICE)
    v_t = torch.randn(1, h, kv, d, dtype=torch.float16, device=DEVICE)
    samples, finite = measure(lambda: torch_npu.npu_fusion_attention(
        q_t, k_t, v_t, h, "BNSD", scale=1.0 / math.sqrt(d), keep_prob=1.0))
    add("mha_bhsd", f"B=1,H={h},Q={q},KV={kv},D={d}", samples, finite)

    # GQA forward BSHD: reference case example_gqa_fwd_bshd.
    hq, hkv, seq, d = 16, 1, 1024, 128
    q_g = torch.randn(1, seq, hq, d, dtype=torch.float16, device=DEVICE)
    k_g = torch.randn(1, seq, hkv, d, dtype=torch.float16, device=DEVICE)
    v_g = torch.randn(1, seq, hkv, d, dtype=torch.float16, device=DEVICE)
    samples, finite = measure(lambda: torch_npu.npu_fusion_attention(
        q_g, k_g, v_g, hq, "BSND", scale=1.0 / math.sqrt(d), keep_prob=1.0))
    add("gqa_fwd_bshd", f"B=1,Hq={hq},Hkv={hkv},S={seq},D={d}", samples, finite)

    # mHC pre: reference case example_mhc_pre.
    tokens, hidden, hc = 2048, 4096, 4
    x_m = torch.randn(tokens, hc, hidden, dtype=torch.bfloat16, device=DEVICE)
    phi = torch.randn(hc * hc + 2 * hc, hc * hidden, dtype=torch.float32, device=DEVICE)
    alpha = torch.full((3,), 0.5, dtype=torch.float32, device=DEVICE)
    bias = torch.full((hc * hc + 2 * hc,), 0.01, dtype=torch.float32, device=DEVICE)
    gamma = torch.randn(hc, hidden, dtype=torch.float32, device=DEVICE)
    samples, finite = measure(lambda: torch_npu.npu_mhc_pre(
        x_m, phi, alpha, bias, gamma=gamma, out_flag=1))
    add("mhc_pre", f"T={tokens},hidden={hidden},hc={hc},sinkhorn=10", samples, finite)

    # mHC post: reference case example_mhc_post.
    tokens, hidden, hc = 4096, 2560, 4
    x_p = torch.randn(tokens, hc, hidden, dtype=torch.bfloat16, device=DEVICE)
    h_res = torch.rand(tokens, hc, hc, dtype=torch.float32, device=DEVICE)
    h_out = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=DEVICE)
    h_post = torch.rand(tokens, hc, dtype=torch.float32, device=DEVICE)
    samples, finite = measure(lambda: torch_npu.npu_mhc_post(x_p, h_res, h_out, h_post))
    add("mhc_post", f"T={tokens},hidden={hidden},hc={hc}", samples, finite)

    # mHC sinkhorn alone, with the reference repeat count.
    tokens, hc = 2048, 4
    x_s = torch.rand(tokens, hc, hc, dtype=torch.float32, device=DEVICE)
    samples, finite = measure(lambda: torch_npu.npu_mhc_sinkhorn(
        x_s, eps=1e-6, num_iters=10, out_flag=0))
    add("mhc_sinkhorn", f"T={tokens},hc={hc},iters=10", samples, finite)

    # Split-K GEMM: reference shape M=N=K=4096, split_k=4.
    size, split_k = 4096, 4
    k_part = size // split_k
    a = torch.randn(size, size, dtype=torch.float16, device=DEVICE)
    b = torch.randn(size, size, dtype=torch.float16, device=DEVICE)
    def splitk():
        result = torch.matmul(a[:, :k_part], b[:k_part, :])
        for s in range(1, split_k):
            result.add_(torch.matmul(a[:, s * k_part:(s + 1) * k_part],
                                     b[s * k_part:(s + 1) * k_part, :]))
        return result
    samples, finite = measure(splitk)
    add("splitk_gemm", f"M=N=K={size},split_k={split_k}", samples, finite)

    # SwiGLU MLP with a large intermediate width.
    tokens, hidden, inter = 1024, 1024, 4096
    x = torch.randn(tokens, hidden, dtype=torch.float16, device=DEVICE) * 0.02
    wg = torch.randn(inter, hidden, dtype=torch.float16, device=DEVICE) * 0.02
    wu = torch.randn(inter, hidden, dtype=torch.float16, device=DEVICE) * 0.02
    wd = torch.randn(hidden, inter, dtype=torch.float16, device=DEVICE) * 0.02
    def mlp():
        gate = torch.matmul(x, wg.t())
        up = torch.matmul(x, wu.t())
        return torch.matmul(gate * torch.sigmoid(gate) * up, wd.t())
    samples, finite = measure(mlp)
    add("swiglu_mlp", f"T={tokens},H={hidden},I={inter}", samples, finite)

    with open("complex_measured.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["op", "shape", "sample", "us"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote complex_measured.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
