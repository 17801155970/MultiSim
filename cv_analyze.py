#!/usr/bin/env python3
"""Summarize the AIC+AIV CV mix measurements and compare with MultiSim predictions."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from extended import predict

ROOT = Path(__file__).resolve().parent
ACT = {
    "cv_mm_add": "sub",      # Add uses the same binary read/write shape as Sub.
    "cv_mm_relu": "relu",
    "cv_mm_sigmoid": "sigmoid",
    "cv_mm_tanh": "tanh",
    "cv_mm_silu": "silu",
}


def read_csv(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    c = json.loads((ROOT / "pr9579.json").read_text())
    rows = read_csv("cv_measured.csv")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["op"], int(r["blocks"]))].append(float(r["us"]))
    out = []
    for op in ACT:
        for blocks in (1, 8, 28):
            vals = groups[(op, blocks)]
            aic = predict(c, blocks, 4, "bmm128x128x64")["us"]
            aiv_block = predict(c, 2, 2, ACT[op])["us"]
            aiv_all = predict(c, 2 * blocks, 2, ACT[op])["us"]
            sim_block = aic + aiv_block
            sim_all = aic + aiv_all
            mean = statistics.mean(vals)
            out.append(
                {
                    "op": op,
                    "blocks": blocks,
                    "tiles": 4,
                    "measured_us": f"{mean:.4f}",
                    "std_us": f"{statistics.stdev(vals) if len(vals) > 1 else 0:.4f}",
                    "min_us": f"{min(vals):.4f}",
                    "max_us": f"{max(vals):.4f}",
                    "aic_us": f"{aic:.4f}",
                    "aiv_block_us": f"{aiv_block:.4f}",
                    "aiv_all_us": f"{aiv_all:.4f}",
                    "sim_block_us": f"{sim_block:.4f}",
                    "sim_all_us": f"{sim_all:.4f}",
                    "err_block_pct": f"{100 * (sim_block - mean) / mean:.2f}",
                    "err_all_pct": f"{100 * (sim_all - mean) / mean:.2f}",
                }
            )
    with (ROOT / "cv_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote cv_summary.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
