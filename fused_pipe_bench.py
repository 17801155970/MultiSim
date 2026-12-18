#!/usr/bin/env python3
"""Minimal workload runner for the built-in fused-op PipeTimeline captures.

Run under msprof op, e.g.:

  msprof op --kernel-name=FlashAttentionScore --replay-mode=kernel \
    --warm-up=0 --launch-count=1 --aic-metrics=PipeTimeline \
    --output=/path/to/out python fused_pipe_bench.py mha

  msprof op --kernel-name=MhcPost --replay-mode=kernel \
    --warm-up=0 --launch-count=1 --aic-metrics=PipeTimeline \
    --output=/path/to/out python fused_pipe_bench.py mhc_post

The committed fused_pipe_*_trace.json.gz files are the card-2 outputs of
these two commands.  This script is only needed when collecting fresh data.
"""
import argparse
import math

import torch
import torch_npu


def run_mha():
    h, q, kv, d = 32, 256, 256, 64
    q_t = torch.randn(1, h, q, d, dtype=torch.float16, device="npu")
    k_t = torch.randn(1, h, kv, d, dtype=torch.float16, device="npu")
    v_t = torch.randn(1, h, kv, d, dtype=torch.float16, device="npu")
    for _ in range(7):
        out = torch_npu.npu_fusion_attention(
            q_t, k_t, v_t, h, "BNSD",
            scale=1.0 / math.sqrt(d), keep_prob=1.0,
        )[0]
    return out


def run_mhc_post():
    t, hc, d = 4096, 4, 2560
    x = torch.randn(t, hc, d, dtype=torch.bfloat16, device="npu")
    h_res = torch.rand(t, hc, hc, dtype=torch.float32, device="npu")
    h_out = torch.randn(t, d, dtype=torch.bfloat16, device="npu")
    h_post = torch.rand(t, hc, dtype=torch.float32, device="npu")
    for _ in range(3):
        y = torch_npu.npu_mhc_post(x, h_res, h_out, h_post)
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("mha", "mhc_post"))
    parser.add_argument("--device", type=int, default=2)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    out = run_mha() if args.case == "mha" else run_mhc_post()
    torch.npu.synchronize()
    print(out.shape)


if __name__ == "__main__":
    main()
