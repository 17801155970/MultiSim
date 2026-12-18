#!/usr/bin/env python3
"""Build normalized msprof PipeTimeline and MultiSim pipeline payloads.

The raw inputs are `msprof op --aic-metrics=PipeTimeline` traces captured on
card 2 for MHA BHSD (kernel FlashAttentionScore) and mHC post (MhcPost).
Only the core0 group is extracted for the report figure; the full task
duration comes from OpBasicInfo.csv.

The MultiSim comparison is deliberately a *pipeline slice*, not a cycle-level
model of the fused kernel:
  * MHA BHSD: one head on one AIC + two AIV, QK^T -> softmax -> PV.
  * mHC post: the current repository has no dedicated fused-AIV model.  A
    56x35 swiglu-equivalent AIV tile proxy with the same read+write byte
    volume is used to expose the pipeline shape; this is not a semantic mHC
    model.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from complex_model import roofline
from extended import CUBE, predict
from layers import trace_case


ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "pr9579.json").read_text())
GROUPS = {
    "mte2": "MTE2 / 读",
    "mte1": "MTE1",
    "cube": "CUBE / MAC",
    "fixp": "Fixpipe / 写",
    "vector": "Vector",
    "mte3": "MTE3 / 写",
    "tail": "模型完成尾",
}


def read_trace(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)["traceEvents"]
    with open(path, encoding="utf-8") as f:
        return json.load(f)["traceEvents"]


def task_duration(path):
    with open(path, newline="", encoding="utf-8") as f:
        return float(next(csv.DictReader(f))["Task Duration(us)"])


def complex_event(op):
    with open(ROOT / "complex_summary.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["op"] == op:
                return float(row["median_us"])
    return None


def load_core0(events, mapping):
    selected = []
    for e in events:
        if e.get("ph") != "X" or e.get("pid") not in mapping:
            continue
        pipe = e.get("tid")
        if pipe == "SCALAR" or pipe not in {
            "MTE2", "MTE1", "CUBE", "FIXP", "VECTOR", "MTE3"
        }:
            continue
        selected.append((mapping[e["pid"]], pipe.lower(),
                         e["ts"], e["ts"] + e.get("dur", 0.0)))
    if not selected:
        raise ValueError("no PipeTimeline events for core0")
    t0 = min(a for _, _, a, _ in selected)
    out = defaultdict(list)
    for row, pipe, a, b in selected:
        out[pipe].append({"row": row, "start": a - t0, "end": b - t0})
    return out, max(b - t0 for _, _, a, b in selected)


def make_groups(events, rows, order):
    out = []
    for stage in order:
        row_list = []
        for row in rows:
            bars = [
                {"start": x["start"], "end": x["end"]}
                for x in events.get(stage, [])
                if x["row"] == row
            ]
            row_list.append({"label": row, "bars": bars})
        out.append({"stage": stage, "label": GROUPS[stage], "rows": row_list})
    return out


def aic_stage(op, tiles, offset):
    s, phases = trace_case(CFG, op, cores=1, tiles=tiles, hot=0, miss=False)
    t0 = min(v[0] for v in phases.values())
    out = defaultdict(list)
    max_end = t0
    m, k, n = CUBE[op]
    cycles = (
        CFG["mmad_start_cycles"]
        + m * k * n / 4096 * CFG["mmad_cycles_per_fractal"]
        + CFG.get("mmad_issue_cycles", 0)
    )
    for t in range(tiles):
        read = phases[(0, 2 * t)]
        write = phases[(0, 2 * t + 1)]
        out["mte2"].append(
            ((read[0] - t0) / 1000 + offset, (read[1] - t0) / 1000 + offset)
        )
        c0 = read[1] + CFG["barrier_ns"] + s.dma
        mte1 = s.read / CFG["l1_to_l0_GBs"] / 1000
        mac = cycles * 1000 / CFG["mhz"] / 1000
        out["mte1"].append(
            ((c0 - t0) / 1000 + offset, (c0 - t0) / 1000 + offset + mte1)
        )
        out["cube"].append(
            ((c0 - t0) / 1000 + offset + mte1,
             (c0 - t0) / 1000 + offset + mte1 + mac)
        )
        out["fixp"].append(
            ((write[0] - t0) / 1000 + offset, (write[1] - t0) / 1000 + offset)
        )
        max_end = max(max_end, write[1])
    return out, (max_end - t0) / 1000 + offset


def aiv_softmax(tiles, offset):
    s, phases = trace_case(CFG, "softmax", cores=2, tiles=tiles, hot=0, miss=False)
    t0 = min(v[0] for v in phases.values())
    out = defaultdict(list)
    max_end = t0
    for core in range(2):
        for t in range(tiles):
            read = phases[(core, 2 * t)]
            write = phases[(core, 2 * t + 1)]
            out["mte2"].append(
                ((read[0] - t0) / 1000 + offset,
                 (read[1] - t0) / 1000 + offset, core)
            )
            c0 = read[1] + CFG["barrier_ns"] + s.dma
            out["vector"].append(
                ((c0 - t0) / 1000 + offset, (write[0] - t0) / 1000 + offset, core)
            )
            out["mte3"].append(
                ((write[0] - t0) / 1000 + offset,
                 (write[1] - t0) / 1000 + offset, core)
            )
            max_end = max(max_end, write[1])
    return out, (max_end - t0) / 1000 + offset


def simulate_mha():
    qk, qk_end = aic_stage("bmm128x64x128", 4, 0.0)
    softmax, sm_end = aiv_softmax(4, qk_end)
    pv, pv_end = aic_stage("bmm128x128x64", 4, sm_end)
    events = defaultdict(list)
    for source in (qk, pv):
        for stage, values in source.items():
            for a, b in values:
                events[stage].append({"row": "AIC core0", "start": a, "end": b})
    for stage, values in softmax.items():
        for a, b, core in values:
            events[stage].append(
                {"row": f"AIV core0/{core}", "start": a, "end": b}
            )
    full = sum(
        predict(CFG, cores, tiles, op)["us"]
        for cores, tiles, op in (
            (28, 5, "bmm128x64x128"),
            (56, 5, "softmax"),
            (28, 5, "bmm128x128x64"),
        )
    )
    return events, pv_end, full


def simulate_mhc_post():
    # 189 MB working set is far above the 128 MiB L2; use the streaming branch
    # to expose the cold-cache pipeline.  The 56x35 swiglu tile proxy matches
    # the read+write byte volume of mHC post (192.7 MB vs 189.1 MB).
    s, phases = trace_case(
        CFG, "swiglu", cores=56, tiles=35, hot=0, miss=True
    )
    t0 = min(v[0] for v in phases.values())
    events = defaultdict(list)
    max_end = t0
    for core in (0, 1):
        for t in range(35):
            read = phases[(core, 2 * t)]
            write = phases[(core, 2 * t + 1)]
            events["mte2"].append({
                "row": f"AIV core0/{core}",
                "start": (read[0] - t0) / 1000,
                "end": (read[1] - t0) / 1000,
            })
            c0 = read[1] + CFG["barrier_ns"] + s.dma
            events["vector"].append({
                "row": f"AIV core0/{core}",
                "start": (c0 - t0) / 1000,
                "end": (write[0] - t0) / 1000,
            })
            events["mte3"].append({
                "row": f"AIV core0/{core}",
                "start": (write[0] - t0) / 1000,
                "end": (write[1] - t0) / 1000,
            })
            max_end = max(max_end, write[1])
    finish = s.finish() / 1000 - t0 / 1000
    branch = max_end / 1000 - t0 / 1000
    if finish > branch:
        for core in (0, 1):
            events["tail"].append({
                "row": f"AIV core0/{core}",
                "start": branch,
                "end": finish,
            })
    weighted = predict(CFG, 56, 35, "swiglu")["us"]
    return events, branch, weighted, finish


def output_files(output):
    root = Path(output)
    traces = sorted(root.glob("OPPROF_*/trace.json"))
    basics = sorted(root.glob("OPPROF_*/OpBasicInfo.csv"))
    if not traces or not basics:
        raise ValueError(f"no OPPROF trace/OpBasicInfo under {root}")
    return traces[-1], basics[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attn-output", help="msprof op output dir for FlashAttentionScore"
    )
    parser.add_argument(
        "--mhc-output", help="msprof op output dir for MhcPost"
    )
    args = parser.parse_args()
    if args.attn_output:
        att_trace, att_basic = output_files(args.attn_output)
    else:
        att_trace = ROOT / "fused_pipe_attn_trace.json.gz"
        att_basic = ROOT / "fused_pipe_attn_basic.csv"
    if args.mhc_output:
        mhc_trace, mhc_basic = output_files(args.mhc_output)
    else:
        mhc_trace = ROOT / "fused_pipe_mhc_trace.json.gz"
        mhc_basic = ROOT / "fused_pipe_mhc_basic.csv"
    att_events = read_trace(att_trace)
    mhc_events = read_trace(mhc_trace)

    measured_rows = ["AIC core0", "AIV core0/0", "AIV core0/1"]
    aiv_rows = ["AIV core0/0", "AIV core0/1"]
    measured_att, measured_att_span = load_core0(
        att_events,
        {
            "core0.cubecore": "AIC core0",
            "core0.veccore0": "AIV core0/0",
            "core0.veccore1": "AIV core0/1",
        },
    )
    measured_mhc, measured_mhc_span = load_core0(
        mhc_events,
        {"core0.veccore0": "AIV core0/0", "core0.veccore1": "AIV core0/1"},
    )
    att_task = task_duration(att_basic)
    mhc_task = task_duration(mhc_basic)
    sim_att, sim_att_span, sim_att_full = simulate_mha()
    sim_mhc, sim_mhc_branch, sim_mhc_weighted, sim_mhc_finish = simulate_mhc_post()

    att_rows = ["AIC core0", "AIV core0/0", "AIV core0/1"]
    payload = {
        "mha_bhsd": {
            "label": "MHA BHSD",
            "task_us": att_task,
            "measured_core0_span_us": measured_att_span,
            "measured_event_us": complex_event("mha_bhsd"),
            "measured": make_groups(
                measured_att, att_rows,
                ["mte2", "mte1", "cube", "fixp", "vector", "mte3"],
            ),
            "sim": make_groups(
                sim_att, att_rows,
                ["mte2", "mte1", "cube", "fixp", "vector", "mte3"],
            ),
            "sim_pipeline_us": sim_att_span,
            "sim_full_stage_us": sim_att_full,
            "roofline_us": roofline(CFG, "mha_bhsd")["roofline_us"],
            "max_us": max(measured_att_span, sim_att_span),
            "measured_title": (
                "实测 · msprof op PipeTimeline · core0 组"
                f"（全核 task {att_task:.3f} µs）"
            ),
            "sim_title": (
                "仿真 · MultiSim 单 head 阶段模型"
                "（QK→softmax→PV；单 AIC + 2 AIV）"
            ),
            "sim_note": "miss=False，单 head/核心组；未模拟融合重叠",
        },
        "mhc_post": {
            "label": "mHC post",
            "task_us": mhc_task,
            "measured_core0_span_us": measured_mhc_span,
            "measured_event_us": complex_event("mhc_post"),
            "measured": make_groups(
                measured_mhc, aiv_rows, ["mte2", "vector", "mte3"]
            ),
            "sim": make_groups(
                sim_mhc, aiv_rows, ["mte2", "vector", "mte3", "tail"]
            ),
            "sim_pipeline_us": sim_mhc_finish,
            "sim_weighted_us": sim_mhc_weighted,
            "roofline_us": roofline(CFG, "mhc_post")["roofline_us"],
            "max_us": max(measured_mhc_span, sim_mhc_finish),
            "measured_title": (
                "实测 · msprof op PipeTimeline · core0 组"
                f"（全核 task {mhc_task:.3f} µs）"
            ),
            "sim_title": (
                "仿真 · MultiSim AIV 代理（56×35 swiglu 等效 tile，"
                "流式/缺页分支）"
            ),
            "sim_note": (
                "无专用 mHC post 融合模型；代理读写字节量 192.7 MB，"
                f"加权模型 {sim_mhc_weighted:.2f} µs"
            ),
        },
    }
    (ROOT / "fused_pipe.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    with open(ROOT / "fused_pipe_summary.csv", "w", newline="", encoding="utf-8") as f:
        fields = [
            "op", "label", "task_us", "core0_span_us", "event_us",
            "sim_pipeline_us", "sim_full_stage_us", "sim_weighted_us",
            "roofline_us", "note",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key in ("mha_bhsd", "mhc_post"):
            row = payload[key]
            writer.writerow({
                "op": key,
                "label": row["label"],
                "task_us": f"{row['task_us']:.3f}",
                "core0_span_us": f"{row['measured_core0_span_us']:.3f}",
                "event_us": f"{row['measured_event_us']:.3f}",
                "sim_pipeline_us": f"{row['sim_pipeline_us']:.3f}",
                "sim_full_stage_us": (
                    f"{row['sim_full_stage_us']:.3f}"
                    if "sim_full_stage_us" in row else ""
                ),
                "sim_weighted_us": (
                    f"{row['sim_weighted_us']:.3f}"
                    if "sim_weighted_us" in row else ""
                ),
                "roofline_us": f"{row['roofline_us']:.3f}",
                "note": row["sim_note"],
            })
    print("wrote fused_pipe.json and fused_pipe_summary.csv")


if __name__ == "__main__":
    main()
