#!/usr/bin/env python3
"""Summarise complex_measured.csv and add the 950PR roofline lower bound."""
import csv
import json
import statistics
from pathlib import Path

from complex_model import CASES, roofline


def main():
    config = json.loads(Path("pr9579.json").read_text())
    samples = {}
    for row in csv.DictReader(open("complex_measured.csv", newline="", encoding="utf-8")):
        samples.setdefault(row["op"], []).append(float(row["us"]))

    rows = []
    for name in CASES:
        values = samples.get(name, [])
        if len(values) != 21:
            raise SystemExit(f"{name}: expected 21 samples, got {len(values)}")
        meta = CASES[name]
        model = roofline(config, name)
        median = statistics.median(values)
        rows.append({
            "op": name,
            "label": meta["label"],
            "shape": meta["shape"],
            "reference_case": meta["reference_case"],
            "samples": len(values),
            "median_us": f"{median:.6f}",
            "mean_us": f"{statistics.mean(values):.6f}",
            "min_us": f"{min(values):.6f}",
            "max_us": f"{max(values):.6f}",
            "flops": meta["flops"],
            "bytes": meta["bytes"],
            "compute_us": f"{model['compute_us']:.6f}",
            "memory_us": f"{model['memory_us']:.6f}",
            "launch_us": f"{model['launch_us']:.6f}",
            "roofline_us": f"{model['roofline_us']:.6f}",
            "measured_over_roofline": f"{median / model['roofline_us']:.4f}",
            "flops_note": meta["flops_note"],
            "bytes_note": meta["bytes_note"],
        })

    with open("complex_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['label']:<20} median={row['median_us']:>9} us  "
            f"roofline={row['roofline_us']:>9} us  "
            f"ratio={row['measured_over_roofline']}"
        )


if __name__ == "__main__":
    main()
