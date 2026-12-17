"""Build the HTML report for the 950PR layer suite."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from extended import CUBE, NEW_OPS
from layers import trace_case


ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with open(ROOT / name, newline='') as f:
        return list(csv.DictReader(f))


def num(value, digits=3):
    return '' if value in (None, '') else f'{float(value):.{digits}f}'


def lookup(rows, metric, op, cores=None, tiles=None, hot=None, rounds=None):
    for r in rows:
        if r['metric'] != metric or r['op'] != op:
            continue
        if cores is not None and int(r['cores']) != cores:
            continue
        if tiles is not None and int(r['tiles']) != tiles:
            continue
        if hot is not None and int(r['hot']) != hot:
            continue
        if rounds is not None and int(r['rounds']) != rounds:
            continue
        return r
    return None


def trace_svg(c, op, out, title, subtitle):
    s, phases = trace_case(c, op, cores=1, tiles=4, hot=1, miss=False)
    rows = []
    for t in range(4):
        read = phases[(0, 2 * t)]
        write = phases[(0, 2 * t + 1)]
        compute_start = read[1] + c['barrier_ns'] + s.dma
        rows.append((t, read[0], read[1], compute_start, write[0], write[1]))
    next_reads = {r[0]: (rows[r[0] + 1][1] if r[0] + 1 < len(rows) else None)
                  for r in rows}
    max_time = max(r[5] for r in rows) / 1000
    if max_time <= 0:
        max_time = 1
    width, height = 1120, 300
    left, right, top, row_h = 96, 24, 64, 44
    plot_w = width - left - right
    def x(t):
        return left + (t / 1000) / max_time * plot_w
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="Microsoft YaHei, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>',
        f'<text x="24" y="28" font-size="18" font-weight="700" fill="#0f172a">{title}</text>',
        f'<text x="24" y="48" font-size="12" fill="#64748b">{subtitle}</text>',
        f'<line x1="{left}" y1="{height-26}" x2="{width-right}" y2="{height-26}" stroke="#cbd5e1"/>',
    ]
    ticks = max(1, int(max_time + 0.999))
    for k in range(ticks + 1):
        ts = k
        if ts > max_time + 1e-9:
            break
        xx = x(ts * 1000)
        parts.append(f'<line x1="{xx:.1f}" y1="{height-26}" x2="{xx:.1f}" y2="{height-21}" stroke="#94a3b8"/>')
        parts.append(f'<text x="{xx:.1f}" y="{height-9}" font-size="11" fill="#64748b" text-anchor="middle">{ts}</text>')
    parts.append(f'<text x="{width-right}" y="{height-9}" font-size="11" fill="#64748b" text-anchor="end">时间 / µs</text>')
    # colors
    colors = {'read': '#2563eb', 'compute': '#f59e0b', 'write': '#059669', 'barrier': '#94a3b8'}
    # legend
    lx = 360
    write_label = '写 / Fixpipe' if op in CUBE else '写 / MTE3'
    for name, label in (('read', '读 / MTE2'), ('compute', '计算 + stage'),
                        ('write', write_label), ('barrier', 'barrier / DMA')):
        parts.append(f'<rect x="{lx}" y="18" width="14" height="14" rx="3" fill="{colors[name]}"/>')
        parts.append(f'<text x="{lx+20}" y="29" font-size="11" fill="#334155">{label}</text>')
        lx += 175
    for idx, (t, rs, re_, cs, ws, we) in enumerate(rows):
        y = top + idx * row_h
        parts.append(f'<text x="24" y="{y+24}" font-size="12" fill="#334155">tile {t}</text>')
        segs = [
            (rs, re_, 'read', f'read {rs/1000:.3f}–{re_/1000:.3f} µs'),
            (cs, ws, 'compute', f'compute/stage {cs/1000:.3f}–{ws/1000:.3f} µs'),
            (ws, we, 'write', f'write {ws/1000:.3f}–{we/1000:.3f} µs'),
        ]
        nxt = next_reads[t]
        if nxt is not None:
            segs.append((we, nxt, 'barrier', f'barrier/DMA {we/1000:.3f}–{nxt/1000:.3f} µs'))
        for a, b, kind, tip in segs:
            if b <= a:
                continue
            xa, xb = x(a), x(b)
            if xb - xa < 0.7:
                xb = xa + 0.7
            parts.append(
                f'<rect x="{xa:.1f}" y="{y}" width="{xb-xa:.1f}" height="26" '
                f'fill="{colors[kind]}"><title>{tip}</title></rect>'
            )
    parts.append('</svg>')
    (ROOT / out).write_text('\n'.join(parts), encoding='utf-8')


def load_ticks():
    rows = read_csv('trace_ticks.csv')
    cal = read_csv('trace_calibration.csv')
    ticks_per_us = 1000.0
    if len(cal) >= 2:
        a, b = cal[-2], cal[-1]
        t1 = int(a['end_tick']) - int(a['start_tick'])
        t2 = int(b['end_tick']) - int(b['start_tick'])
        e1, e2 = float(a['event_us']), float(b['event_us'])
        if e2 > e1:
            ticks_per_us = (t2 - t1) / (e2 - e1)
    groups = defaultdict(dict)
    for r in rows:
        groups[r['op']].setdefault(int(r['tile']), {})[r['stage']] = (
            int(r['start_tick']), int(r['end_tick']))
    return groups, ticks_per_us


def trace_compare_svg(c, trace_op, sim_op, groups, ticks_per_us, out, title):
    meas = groups[trace_op]
    stages = ['read', 'mte1', 'mac', 'write'] if sim_op in CUBE else ['read', 'compute', 'write']
    t0 = min(meas[t][stages[0]][0] for t in meas)
    measured = {}
    for t in sorted(meas):
        measured[t] = {}
        for stage in stages:
            a, b = meas[t][stage]
            measured[t][stage] = ((a - t0) / ticks_per_us, (b - t0) / ticks_per_us)
    s, phases = trace_case(c, sim_op, cores=1, tiles=4, hot=0, miss=False)
    shift = phases[(0, 0)][0]
    sim = {}
    barrier = {}
    for t in range(4):
        read = phases[(0, 2 * t)]
        write = phases[(0, 2 * t + 1)]
        compute_start = read[1] + c['barrier_ns'] + s.dma
        sim[t] = {
            'read': ((read[0] - shift) / 1000, (read[1] - shift) / 1000),
            'write': ((write[0] - shift) / 1000, (write[1] - shift) / 1000),
        }
        barrier[t] = [((read[1] - shift) / 1000, (compute_start - shift) / 1000)]
        if sim_op in CUBE:
            m, k, n = CUBE[sim_op]
            cycles = (c['mmad_start_cycles'] + m * k * n / 4096 * c['mmad_cycles_per_fractal']
                      + c.get('mmad_issue_cycles', 0))
            mte1 = s.read / c['l1_to_l0_GBs'] / 1000
            mac = cycles * 1000 / c['mhz'] / 1000
            rest = max(0.0, (write[0] - compute_start) / 1000 - mte1 - mac)
            pos = (compute_start - shift) / 1000
            sim[t]['mte1'] = (pos, pos + mte1)
            sim[t]['mac'] = (pos + mte1, pos + mte1 + mac)
            if rest > 1e-9:
                barrier.setdefault(t, []).append((pos + mte1 + mac, pos + mte1 + mac + rest))
        else:
            sim[t]['compute'] = ((compute_start - shift) / 1000, (write[0] - shift) / 1000)
        if t + 1 < 4:
            barrier.setdefault(t, []).append(((write[1] - shift) / 1000,
                                              (phases[(0, 2 * (t + 1))][0] - shift) / 1000))
    max_us = max([b for d in measured.values() for a, b in d.values()] +
                 [b for d in sim.values() for a, b in d.values()])
    max_us = max(max_us, 0.1)
    width, height = 1180, 450
    left, right = 84, 26
    plot_w = width - left - right
    row_h = 30
    def X(v):
        return left + v / max_us * plot_w
    colors = {'read': '#2563eb', 'compute': '#f59e0b', 'mte1': '#7c3aed',
              'mac': '#f59e0b', 'write': '#059669', 'barrier': '#94a3b8'}
    labels = {'read': 'read / MTE2', 'compute': 'compute', 'mte1': 'MTE1',
              'mac': 'MAC', 'write': 'write / Fixpipe' if sim_op in CUBE else 'write / MTE3'}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="Microsoft YaHei, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>',
        f'<text x="22" y="24" font-size="17" font-weight="700" fill="#0f172a">{title}</text>',
        f'<text x="22" y="42" font-size="11.5" fill="#64748b">1 core · 4 tiles · scan · 以首个读阶段对齐；实测阶段含 barrier，仿真阶段另画灰色 barrier/DMA</text>',
    ]
    # legend
    lx = 470
    for name in stages + ['barrier']:
        ch = '#94a3b8' if name == 'barrier' else colors[name]
        parts.append(f'<rect x="{lx}" y="16" width="13" height="13" rx="3" fill="{ch}"/>')
        parts.append(f'<text x="{lx+18}" y="27" font-size="11" fill="#334155">{labels.get(name,name)}</text>')
        lx += 135 if name == 'read' else 110
    def panel(y, title_label, data, gaps=None, total_label=False):
        parts.append(f'<text x="22" y="{y-10}" font-size="13" font-weight="700" fill="#0f172a">{title_label}</text>')
        axis_y = y + 4 * row_h + 8
        for k in range(int(max_us) + 2):
            if k > max_us + 1e-9:
                break
            xx = X(k)
            parts.append(f'<line x1="{xx:.1f}" y1="{y-4}" x2="{xx:.1f}" y2="{axis_y}" stroke="#e2e8f0"/>')
        for t in range(4):
            yy = y + t * row_h
            parts.append(f'<text x="22" y="{yy+20}" font-size="11.5" fill="#334155">tile {t}</text>')
            if gaps:
                for a, b in gaps.get(t, []):
                    if b > a:
                        parts.append(
                            f'<rect x="{X(a):.1f}" y="{yy}" width="{max(0.7,X(b)-X(a)):.1f}" '
                            f'height="20" fill="{colors["barrier"]}" opacity="0.7">'
                            f'<title>barrier/DMA {a:.3f}–{b:.3f} µs</title></rect>')
            for stage in stages:
                a, b = data[t][stage]
                if b <= a:
                    continue
                parts.append(
                    f'<rect x="{X(a):.1f}" y="{yy}" width="{max(0.7,X(b)-X(a)):.1f}" '
                    f'height="20" fill="{colors[stage]}"><title>{labels[stage]} '
                    f'{a:.3f}–{b:.3f} µs</title></rect>')
        parts.append(f'<line x1="{left}" y1="{axis_y}" x2="{width-right}" y2="{axis_y}" stroke="#94a3b8"/>')
        for k in range(int(max_us) + 2):
            if k > max_us + 1e-9:
                break
            xx = X(k)
            parts.append(f'<line x1="{xx:.1f}" y1="{axis_y}" x2="{xx:.1f}" y2="{axis_y+5}" stroke="#94a3b8"/>')
            parts.append(f'<text x="{xx:.1f}" y="{axis_y+17}" font-size="10.5" fill="#64748b" text-anchor="middle">{k}</text>')
        parts.append(f'<text x="{width-right}" y="{axis_y+17}" font-size="10.5" fill="#64748b" text-anchor="end">µs</text>')
    panel(92, '实测 · SYS_CNT 时间戳（阶段间 PipeBarrier）', measured)
    panel(272, '仿真 · MultiSim 事件日历', sim, barrier)
    parts.append('</svg>')
    (ROOT / out).write_text('\n'.join(parts), encoding='utf-8')
    meas_avg = {st: statistics.mean((measured[t][st][1] - measured[t][st][0]) for t in measured)
                for st in stages}
    sim_avg = {st: statistics.mean((sim[t][st][1] - sim[t][st][0]) for t in sim)
               for st in stages}
    return meas_avg, sim_avg


def pipeline_rows():
    rows = read_csv('layer_pipeline.csv')
    return {r['op']: r for r in rows if r['block'] == '1'}


def pipe_bar(values, labels, colors):
    total = sum(v for v in values if v > 0)
    if total <= 0:
        return ''
    spans = []
    for value, label, color in zip(values, labels, colors):
        if value <= 0:
            continue
        spans.append(
            f'<span style="display:inline-block;height:100%;width:{100*value/total:.2f}%;'
            f'background:{color}" title="{label} {value:.3f} µs"></span>'
        )
    return ''.join(spans)


def main():
    c = json.loads((ROOT / 'pr9579.json').read_text())
    results = read_csv('layer_results.csv')
    summary = {r['op']: r for r in read_csv('layer_summary.csv')}
    pipeline = pipeline_rows()
    measured = read_csv('layer_measured.csv')
    measured_cases = {(int(r['cores']), int(r['tiles']), int(r['hot']),
                       r['op'], int(r['rounds'])) for r in measured}

    trace_svg(c, 'sub', 'layer_trace_aiv.svg',
              'AIV sub · 仿真流水', '1 core · 4 tiles · hot=1 · hit 服务 · 模型事件轨迹')
    trace_svg(c, 'bmm128x128x64', 'layer_trace_aic.svg',
              'AIC bmm128x128x64 · 仿真流水', '1 core · 4 tiles · hot=1 · hit 服务 · 模型事件轨迹')
    trace_groups, ticks_per_us = load_ticks()
    trace_cases = [
        ('aiv_sub', 'sub', 'trace_compare_aiv_sub.svg',
         'AIV sub · 实测与仿真流水'),
        ('aiv_sigmoid', 'sigmoid', 'trace_compare_aiv_sigmoid.svg',
         'AIV sigmoid · 实测与仿真流水'),
        ('aic_bmm128x128x64', 'bmm128x128x64', 'trace_compare_aic.svg',
         'AIC bmm128x128x64 · 实测与仿真流水'),
    ]
    trace_stats = {}
    for trace_op, sim_op, out, title in trace_cases:
        meas_avg, sim_avg = trace_compare_svg(c, trace_op, sim_op, trace_groups,
                                               ticks_per_us, out, title)
        trace_stats[sim_op] = (meas_avg, sim_avg)
    trace_stat_rows = []
    trace_labels = {
        'sub': ('AIV sub', ['read', 'compute', 'write']),
        'sigmoid': ('AIV sigmoid', ['read', 'compute', 'write']),
        'bmm128x128x64': ('AIC bmm128x128x64', ['read', 'mte1', 'mac', 'write']),
    }
    for op, (name, stages) in trace_labels.items():
        meas_avg, sim_avg = trace_stats[op]
        for stage in stages:
            m = meas_avg[stage] * 1000
            s = sim_avg[stage] * 1000
            trace_stat_rows.append(
                f'<tr><td>{name}</td><td>{stage}</td>'
                f'<td class="num">{m:.1f}</td><td class="num">{s:.1f}</td>'
                f'<td class="num">{m - s:+.1f}</td></tr>'
            )

    soc = [r for r in results if r['metric'] == 'SoC' and r['error_pct']]
    aiv = [r for r in soc if not r['op'].startswith('bmm')]
    aic = [r for r in soc if r['op'].startswith('bmm')]
    mape = lambda rows: statistics.mean(abs(float(r['error_pct'])) for r in rows)

    # Build the measured layer table from measured rows.
    def m(op, metric, cores, tiles, hot):
        r = lookup(results, metric, op, cores, tiles, hot)
        return r['measured_us'] if r else ''

    def v(op, metric, cores=None, tiles=None, hot=None, rounds=None):
        r = lookup(results, metric, op, cores, tiles, hot, rounds)
        return r['measured_us'] if r else ''

    types = {}
    for op in NEW_OPS:
        types[op] = 'AIC shape' if op in CUBE else 'AIV'
    # AIV vs AIC pipe sections
    aiv_rows = [op for op in NEW_OPS if op not in CUBE and op in pipeline]
    aic_rows = [op for op in NEW_OPS if op in CUBE and op in pipeline]

    def pipe_table(ops):
        out = []
        for op in ops:
            r = pipeline[op]
            if op in CUBE:
                labels = ['MAC', 'MTE1', 'MTE2', 'Fixpipe', 'Scalar']
                colors = ['#2563eb', '#7c3aed', '#0891b2', '#f59e0b', '#94a3b8']
                keys = ['aic_mac_time_us', 'aic_mte1_time_us', 'aic_mte2_time_us',
                        'aic_fixpipe_time_us', 'aic_scalar_time_us']
                duration = r['task_duration_us']
            else:
                labels = ['Vector', 'MTE2', 'MTE3', 'Scalar']
                colors = ['#2563eb', '#0891b2', '#059669', '#94a3b8']
                keys = ['aiv_vec_time_us', 'aiv_mte2_time_us',
                        'aiv_mte3_time_us', 'aiv_scalar_time_us']
                duration = r['task_duration_us']
            values = [float(r[k]) for k in keys]
            bar = pipe_bar(values, labels, colors)
            comp = ' · '.join(f'{lab} {val:.2f}' for lab, val in zip(labels, values))
            out.append(
                f'<tr><td>{op}</td><td class="num">{float(duration):.2f}</td>'
                f'<td><div class="pbar">{bar}</div></td>'
                f'<td class="small">{comp} µs</td></tr>'
            )
        return ''.join(out)

    def measured_table():
        out = []
        for op in NEW_OPS:
            soc1 = v(op, 'SoC', 1, 32, 1)
            soc8 = v(op, 'SoC', 8, 32, 1)
            soc28 = v(op, 'SoC', 28, 32, 1)
            noc = v(op, 'NoC_proxy')
            stor = v(op, 'Storage_proxy')
            cap = v(op, 'Capacity_proxy')
            core = v(op, 'Core')
            out.append(
                f'<tr><td>{op}</td><td>{types[op]}</td>'
                f'<td class="num">{num(core, 4)}</td>'
                f'<td class="num">{num(soc1)}</td><td class="num">{num(soc8)}</td>'
                f'<td class="num">{num(soc28)}</td>'
                f'<td class="num">{num(noc)}</td><td class="num">{num(stor)}</td>'
                f'<td class="num">{num(cap)}</td></tr>'
            )
        return ''.join(out)

    def summary_table():
        out = []
        for op in NEW_OPS:
            r = summary.get(op)
            if not r:
                continue
            out.append(
                f'<tr><td>{op}</td><td class="num">{r["soc_cases"]}</td>'
                f'<td class="num">{num(r["soc_mape"], 2)}</td>'
                f'<td class="num">{num(r["core_mape"], 2)}</td>'
                f'<td class="num">{num(r["noc_error_us"], 2)}</td>'
                f'<td class="num">{num(r["storage_error_us"], 2)}</td>'
                f'<td class="num">{num(r["capacity_error_us"], 2)}</td></tr>'
            )
        return ''.join(out)

    detail = []
    for r in results:
        detail.append(
            f'<tr><td>{r["metric"]}</td><td>{r["op"]}</td>'
            f'<td class="num">{r["cores"]}</td><td class="num">{r["tiles"]}</td>'
            f'<td class="num">{r["hot"]}</td><td class="num">{r["rounds"]}</td>'
            f'<td class="num">{num(r["measured_us"])}</td>'
            f'<td class="num">{num(r["predicted_us"])}</td>'
            f'<td class="num">{num(r["error_us"])}</td>'
            f'<td class="num">{num(r["error_pct"], 2)}</td></tr>'
        )

    cv = c['vector_cost']
    vector_rows = ''.join(
        f'<tr><td>{k}</td><td class="num">{v:.4f}</td></tr>'
        for k, v in cv.items() if k in NEW_OPS
    )

    html = f'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MultiSim 950PR 分层实测与误差分析</title>
<style>
body{{max-width:1180px;margin:auto;padding:28px 20px 60px;font:15px/1.75 "Microsoft YaHei","Segoe UI",system-ui,sans-serif;color:#0f172a;background:#f4f7fb}}
h1{{font-size:32px;line-height:1.25;margin:8px 0 8px}} h2{{font-size:23px;margin:30px 0 10px}}
h3{{font-size:17px;margin:22px 0 8px}} p{{color:#334155}} small{{color:#64748b}}
.hero{{background:linear-gradient(135deg,#0b2233,#12445a);color:white;border-radius:20px;padding:30px 34px}}
.hero p{{color:#cfe2ef}} .k{{font-size:12px;letter-spacing:.12em;color:#7dd3c7;font-weight:700}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}}
.stat{{background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:14px}}
.stat b{{display:block;font-size:25px;color:#0f766e}} .stat span{{font-size:12px;color:#64748b}}
section{{background:white;border:1px solid #e2e8f0;border-radius:16px;padding:22px 26px;margin:18px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{padding:8px 9px;border-bottom:1px solid #e8eef5;text-align:left;vertical-align:top}}
th{{background:#f1f5f9;font-size:12px;color:#475569}} .num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.small{{font-size:12px;color:#64748b}} .warn{{background:#fff7ed;border-left:4px solid #ea580c;padding:12px 15px;border-radius:10px;color:#7c2d12;font-size:13px}}
.note{{background:#f8fafc;border-left:4px solid #0f766e;padding:12px 15px;border-radius:10px;color:#334155;font-size:13px}}
.pbar{{display:flex;height:18px;width:100%;border-radius:4px;overflow:hidden;background:#eef2f7;min-width:240px}}
.pbar span{{display:block}}
figure{{margin:14px 0;border:1px solid #e2e8f0;border-radius:14px;padding:8px;background:#f8fafc}}
figure img{{width:100%;height:auto;display:block}}
figcaption{{font-size:12px;color:#64748b;margin-top:6px}}
details{{margin-top:12px}} summary{{cursor:pointer;color:#0f766e}}
code{{background:#f1f5f9;border-radius:5px;padding:1px 5px;font-size:12.5px}}
pre{{background:#0b2233;color:#dbeafe;border-radius:12px;padding:14px 16px;overflow:auto;font-size:12.5px;line-height:1.6}}
a{{color:#0f766e}}
@media(max-width:850px){{.grid{{grid-template-columns:repeat(2,1fr)}}}}
</style>
<div class="hero">
  <div class="k">MULTISIM / ASCEND 950PR 9579 / 2026-12-17</div>
  <h1>分层实测、流水与误差分析</h1>
  <p>新增 14 个 AIV 算子与 3 个 AIC GEMM 形状；每项 5 次预热 + 21 次设备事件采样取平均。报告覆盖核内 / MTE / NoC 代理 / 存储代理 / SoC 总时延，以及历史 128³ 基线的交叉核对。</p>
</div>

<div class="grid">
  <div class="stat"><b>17</b><span>新算子 / 形状</span></div>
  <div class="stat"><b>90</b><span>测量配置</span></div>
  <div class="stat"><b>1890</b><span>正式事件样本</span></div>
  <div class="stat"><b>{mape(soc):.2f}%</b><span>新 SoC 总时延 MAPE</span></div>
</div>

<section>
<h2>1. 测量环境、协议与设备频率</h2>
<p>服务器 <code>tbe</code> 有 3 张 Ascend 950PR 9579（CANN 9.1.0，NPU 驱动 25.7.rc1）。卡 0 有进程与 Alarm；卡 1 的 <code>curFreq=100 MHz</code>，复跑结果比标称状态慢约 16 倍；本轮固定使用 <code>--device 2</code>。卡 2 空闲时也会降到 100 MHz，测量由 5 次预热触发升频；用仓库内 <code>extended</code> 基线交叉核对，1 核 32 块 contiguous 为 33.15 µs（仓内 34.3 µs），与 1650 MHz 标称结果一致。</p>
<p>每个配置预热 5 次，随后记录 21 次设备流事件，取算术平均（同时保留中位数与原始样本）：每配置 26 次运行，共 {len(measured)} 条正式样本。每组最后一次输出回读校验：AIV 用 FP32 逐元素，AIC 用 FP16 输入 / FP32 输出逐元素；校验失败则整轮退出。<code>collect.py</code> 检查健康、利用率、进程和 SKU；卡 1 的低频问题促使本轮增加 <code>--device</code> 锁卡参数。</p>
<div class="warn"><b>关键发现：</b>千万不能只看 <code>npu-smi info</code> 的“空闲”就直接测量。空闲频率可能为 100 MHz；必须预热、确认 <code>curFreq</code>，并用同机基线做量级核对。卡 1 的 100 MHz 读数不能用于标定。</div>
</section>

<section>
<h2>2. 新算子与分层耗时（实测）</h2>
<p>下表单位均为 µs。Core 为 1 核 32 块、17 轮与 1 轮差分得到的每 tile 每轮核耗时；NoC 代理 = 8 核热地址 − 1 核热地址；Storage 代理 = 28 核扫描 − 28 核热地址；容量代理仅对 <code>sub</code> / <code>copy</code>（56 核 × 64 块）与 <code>bmm128x128x64</code>（28 核 × 64 块）测量。差分是代理量，不是物理 NoC / L2 计数器。</p>
<table><tr><th>算子</th><th>类型</th><th class="num">Core/tile</th><th class="num">SoC 1c</th><th class="num">SoC 8c</th><th class="num">SoC 28c</th><th class="num">NoC 代理</th><th class="num">Storage 代理</th><th class="num">容量代理</th></tr>
{measured_table()}
</table>
<p class="small">SoC 1c/8c/28c 均为热地址、1 轮、32 块；容量代理为扫描 − 热地址。capacity 为空表示该算子未做 64 块容量扫描。</p>
</section>

<section>
<h2>3. 流水：实测管道、实测时间戳与对应仿真时间线</h2>
<h3>3.1 实测 msprof PipeUtilization（1 核）</h3>
<p>由 CANN <code>msprof --aic-metrics=PipeUtilization</code> 采集；AIV 显示 Vector / MTE2 / MTE3 / Scalar，AIC 显示 MAC / MTE1 / MTE2 / Fixpipe / Scalar。各管道可重叠，条形按各管道时间之和归一，只表示占用构成，不是逐周期时序。</p>
<table><tr><th>算子</th><th class="num">任务 µs</th><th>管道构成</th><th>数值</th></tr>{pipe_table(aiv_rows)}</table>
<h3>3.2 实测时间戳流水与对应仿真流水</h3>
<p>实测流水由 <code>trace_probe.asc</code> 在设备上用 <code>GetSystemCycle()</code> 记录：1 核、4 tile、扫描地址，每阶段前后插入 <code>PipeBarrier</code> 以保证时间戳落在阶段边界。两次校准循环（2048 / 8192 次 UB 内 Sub）得到 <b>{ticks_per_us:.1f} ticks/µs</b>（约 1 GHz，1 tick ≈ 1 ns）。因此实测阶段区间包含 barrier 时间，且是<b>串行化的阶段时间线</b>；它不是生产内核的重叠流水。仿真面板为同一算子、1 核、4 tile、scan 地址的事件日历，按首个读阶段对齐；仿真灰色区是显式 barrier/DMA，AIC 的计算区拆成 MTE1 + MAC + barrier。</p>
<figure><img src="trace_compare_aiv_sub.svg" alt="AIV sub 实测与仿真流水"><figcaption>图 1　AIV <code>sub</code>：上=实测 SYS_CNT 时间戳，下=仿真事件日历。蓝=读/MTE2，橙=计算，绿=写/MTE3，灰=barrier/DMA；AIC 的 MTE1 为紫色。</figcaption></figure>
<figure><img src="trace_compare_aiv_sigmoid.svg" alt="AIV sigmoid 实测与仿真流水"><figcaption>图 2　AIV <code>sigmoid</code>：同一层级。计算阶段明显变长，读/写仍由 MTE2/MTE3 承担。</figcaption></figure>
<figure><img src="trace_compare_aic.svg" alt="AIC bmm128x128x64 实测与仿真流水"><figcaption>图 3　AIC <code>bmm128x128x64</code>：实测阶段为 MTE2 / MTE1 / MAC / Fixpipe；仿真把模型 compute 拆成 MTE1、MAC 和剩余 barrier。</figcaption></figure>
<h3>3.3 阶段平均耗时对照（ns / tile）</h3>
<p>下表为 4 个 tile 的平均值。实测列含该阶段后的 barrier；仿真列不含灰色 barrier/DMA，因此应结合图中灰色间隔阅读。AIC 的 MTE1/MAC 在仿真中由模型参数拆出。</p>
<table><tr><th>案例</th><th>阶段</th><th class="num">实测 ns</th><th class="num">仿真 ns</th><th class="num">差 (实测−仿真)</th></tr>
{''.join(trace_stat_rows)}
</table>
<p class="small">层级对应：AIV read = MTE2（GM/NoC/UB 侧），compute = Vector（核/执行单元），write = MTE3（UB→GM）；AIC read = MTE2（GM→L1），MTE1 = L1→L0，MAC = Cube，write = Fixpipe。单位与阶段定义在实测和仿真之间一致；差异主要来自时间戳探针的 barrier 产物、模型对 MTE1/写回的固定开销估计，以及真实流水重叠。</p>
</section>

<section>
<h2>4. 仿真与实测误差</h2>
<p>SoC 总时延共 {len(soc)} 个配置，整体 MAPE {mape(soc):.2f}%；AIV {mape(aiv):.2f}%（{len(aiv)} 个），AIC 形状 {mape(aic):.2f}%（{len(aic)} 个）。Core 列是新一轮校准后的核耗时误差；AIV 通过 <code>vector_cost</code> 拟合，AIC 形状没有重新拟合固定参数。</p>
<table><tr><th>算子</th><th class="num">SoC 配置</th><th class="num">SoC MAPE %</th><th class="num">Core 误差 %</th><th class="num">NoC 误差 µs</th><th class="num">Storage 误差 µs</th><th class="num">容量误差 µs</th></tr>
{summary_table()}
</table>
<div class="note"><b>误差口径：</b>SoC / Core 为相对误差百分比；NoC、Storage、容量列为（仿真 − 实测）的绝对 µs 差值，正号表示模型高估。差分很小时百分比不稳定，因此不对差分强行报 MAPE。完整 74 个 SoC 配置和 16 个 Core 行在 <a href="layer_results.csv">layer_results.csv</a>。</div>
<details><summary>展开全部结果（metric / op / cores / tiles / hot / rounds / measured / predicted）</summary>
<table><tr><th>指标</th><th>算子</th><th class="num">cores</th><th class="num">tiles</th><th class="num">hot</th><th class="num">rounds</th><th class="num">实测</th><th class="num">仿真</th><th class="num">误差 µs</th><th class="num">误差 %</th></tr>
{''.join(detail)}
</table></details>
</section>

<section>
<h2>5. 误差来源分析</h2>
<h3>AIV：核成本已对齐，系统级残余来自共享尾部与容量代理</h3>
<ul>
<li>13 个含计算的新 AIV 算子的 Core 误差约 0（<code>vector_cost</code> 由 1 核 17 轮差分拟合，属于校准集）；系统级 60 个 SoC 配置的 MAPE 为 {mape(aiv):.2f}%。</li>
<li>单输入算子（abs / relu / neg）在高核数热地址下模型高估 6–12%；双输入算子（sub / div / max / min）在 8/28 核热地址下模型低估 6–10%。同一组 tail / 暴露项无法同时覆盖两类读写比例，说明 NoC/共享存储代理需要按流量类型继续拆分。</li>
<li><code>copy</code> 是纯搬运；在 56 核 × 64 块热地址下实测 42.12 µs、模型 51.12 µs（+21.4%），因为从计算算子标定出的 launch/tail 项被完整施加到了无计算的搬运任务上。</li>
<li>容量扫描中，<code>sub</code> 56×64 扫描/热=250.36/74.37 µs，模型 247.84/76.93 µs；模型对这一点的容量斜率基本正确，但热地址端仍偏高。</li>
</ul>
<h3>AIC：形状泛化暴露 MMAD / MTE1 固定开销</h3>
<ul>
<li>3 个新形状的 SoC MAPE 为 8.1–11.7%，Core 低估 7.9–13.8%。</li>
<li>实测 PipeUtilization 显示：<code>bmm128x128x64</code> 的 AIC MTE1 为 4.28 µs / 32 块 ≈ 134 ns/块，而模型用 800 GB/s 假设约 61 ns/块；<code>bmm128x256x64</code> 的 MTE1 为 8.00 µs / 32 块 ≈ 250 ns/块，模型约 123 ns/块。有效 L1→L0 带宽更接近 375–400 GB/s。</li>
<li>核差分还显示每轮 MMAD 有约 49 cycles 的固定发射/屏障成本。一个 1 核子集试探把 <code>mmad_issue_cycles=56</code>、<code>l1_to_l0_GBs=375</code> 联合使用时，1 核平均误差从 7.91% 降到 4.82%；但 128³ 的“1 轮短时延”会从 +0.18% 变为 +8.49%。这说明现有 128³ 标定用尾部/暴露项掩盖了部分阶段成本；在未重标定全部独立集前，本轮把该参数保留为默认 0，避免破坏冻结基线。</li>
</ul>
<div class="warn"><b>结论：</b>多算子的新数据说明当前模型在“核函数级”可迁移，但“形状/流量类型级”仍有系统性残差。最值得做的下一步是统一重标定 AIC barrier/MTE1 与 AIV 尾部（以及在 <code>mmad_issue_cycles</code> 上设置合理默认值），而不是继续给单一算子加特例系数。</div>
</section>

<section>
<h2>6. 本轮优化内容</h2>
<ul>
<li><b>算子覆盖：</b><code>extended.py</code> 新增 14 个 AIV 算子与 3 个 AIC 形状；<code>layer_probe.asc</code> 实现对应 Ascend C 核与逐元素校验。</li>
<li><b>校准：</b>用 1 核 17 轮差分拟合新 AIV 算子的 <code>vector_cost</code>，写入 <code>pr9579.json</code>；AIC 新形状沿用现有形状公式。</li>
<li><b>hot / scan：</b><code>Stream</code> / <code>predict</code> 增加 <code>hot</code> 参数；热地址工作集按每核单份缓冲计算，便于同实测容量扫描对照。</li>
<li><b>设备门禁：</b><code>collect.py</code> 增加 <code>--device</code> 锁卡；本轮据此避开 100 MHz 的卡 1。</li>
<li><b>测量流水：</b>新增 <code>layer_measured.csv</code>（21 样本原始行）、<code>layer_pipeline.csv</code>（msprof 管道占用）、<code>trace_probe.asc</code> / <code>trace_ticks.csv</code> / <code>trace_calibration.csv</code>（SYS_CNT 实测时间戳）、<code>layers.py</code> / <code>layer_report.py</code>；本页和流水 SVG 可复现。</li>
<li><b>预留：</b><code>multisim.py</code> 与 <code>extended.py</code> 支持可选 <code>mmad_issue_cycles</code>，默认 0；本轮不改变已验证基线。</li>
</ul>
<table><tr><th>新增 vector_cost</th><th class="num">值</th></tr>{vector_rows}</table>
<div class="note"><b>回归：</b>在同一服务器上用当前配置重跑 <code>validate</code>、<code>validate --blind</code>、<code>extended --check</code>、<code>cvbench --test</code> 和 <code>report</code>，输出的数值与提交版本一致（Git 只看到 CSV 行尾差异）；说明新增算子 / hot / 扫描扩展没有改变原有 49 / 52 / 34 / 51 / 51 / 192 路径。30 项 Python 测试通过。</div>
<p class="small">其余配置（端口、链路、tail、exposed、cv_service、原有 vector_cost）未改动；AIC 新形状按现有参数预测。</p>
</section>

<section>
<h2>7. 复现</h2>
<pre># 在 950PR 服务器，使用 1650 MHz 卡 2
source /usr/local/Ascend/cann-9.1.0/set_env.sh
bisheng -O2 --npu-arch=dav-3510 layer_probe.asc -o layer -lascendcl -lruntime -lstdc++ -lm
python3 collect.py layer --device 2
bisheng -O2 --npu-arch=dav-3510 trace_probe.asc -o trace_probe -lascendcl -lruntime -lstdc++ -lm
./trace_probe 2          # 写出 trace_ticks.csv / trace_calibration.csv

# 生成误差与报告（仓库根目录）
python layers.py
python layer_report.py</pre>
<p>产物：<a href="layer_measured.csv">layer_measured.csv</a>（1890 行原始样本）、<a href="layer_pipeline.csv">layer_pipeline.csv</a>（msprof 管道占用）、<a href="trace_ticks.csv">trace_ticks.csv</a>、<a href="trace_calibration.csv">trace_calibration.csv</a>、<a href="layer_results.csv">layer_results.csv</a>、<a href="layer_summary.csv">layer_summary.csv</a>、<a href="trace_compare_aiv_sub.svg">AIV sub 对照</a>、<a href="trace_compare_aiv_sigmoid.svg">AIV sigmoid 对照</a>、<a href="trace_compare_aic.svg">AIC 对照</a>。</p>
<p class="small">参考格式：<a href="https://github.com/wang-chonghao/GTSim/tree/main/result">GTSim result</a> 的按算子/逐 tile 报告组织方式；本页数据来自 950PR 9579 实机，不是 GTSim 结果。</p>
</section>
'''
    (ROOT / 'layer_report.html').write_text(html, encoding='utf-8')
    print('wrote layer_report.html')


if __name__ == '__main__':
    main()
