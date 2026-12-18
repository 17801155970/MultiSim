"""Build the HTML report for the 950PR layer suite."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from extended import CUBE, NEW_OPS
from layers import trace_case


ROOT = Path(__file__).resolve().parent

TIME_CSS = """
.tracelegend{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:10px 0 6px;font-size:12px;color:#475569}
.tracelegend span{display:inline-flex;align-items:center;gap:5px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px}
.zhint{margin-left:auto;font-size:11px;color:#64748b}
.timebar{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin:0 0 6px}
.timebar button{background:#f1f5f9;border:1px solid #cbd5e1;border-radius:7px;min-width:30px;height:27px;cursor:pointer;color:#0f172a;font-size:14px;line-height:1;padding:0 9px}
.timebar button:hover{background:#e2e8f0}
.timerange{font-size:11.5px;color:#0f766e;font-variant-numeric:tabular-nums}
.timewrap{border:1px solid #e2e8f0;background:#f8fafc;border-radius:10px;overflow:hidden}
.tracetime{display:block;width:100%;height:330px;cursor:grab;touch-action:none}
.tracetime.dragging{cursor:grabbing}
"""

TIME_JS = """
(function(){
  var node = document.getElementById('trace-payload');
  if(!node) return;
  var TRACE = JSON.parse(node.textContent);
  var COLORS = {read:'#2563eb',compute:'#f59e0b',mte1:'#7c3aed',mac:'#f59e0b',write:'#059669',barrier:'#94a3b8',
    mte2:'#2563eb',cube:'#f59e0b',fixp:'#059669',vector:'#e11d48',mte3:'#0891b2',tail:'#94a3b8'};
  function clamp(v,a,b){ return Math.max(a, Math.min(b, v)); }
  function niceStep(span){
    var raw = span / 8;
    var mag = Math.pow(10, Math.floor(Math.log10(raw || 1e-9)));
    var n = raw / mag;
    var s = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
    return s * mag;
  }
  document.querySelectorAll('canvas.tracetime').forEach(function(canvas){
    var key = canvas.getAttribute('data-case');
    var d = TRACE[key];
    if(!d) return;
    var ctx = canvas.getContext('2d');
    var L = 80, R = 16, ROW = 12, GROUP = 20, TOP1 = 36, TOP2 = 0, AXIS = 0, H = 330;
    var W = 900, viewStart = 0, viewEnd = d.max_us || 1, dragging = null;
    function panelHeight(groups){
      var h = 0;
      for(var i = 0; i < groups.length; i++) h += GROUP + groups[i].rows.length * ROW;
      return h;
    }
    TOP2 = TOP1 + panelHeight(d.measured) + 26;
    AXIS = TOP2 + panelHeight(d.sim) + 10;
    H = AXIS + 36;
    var figure = canvas.closest('figure');
    var rangeEl = figure ? figure.querySelector('.timerange') : null;
    var bar = figure ? figure.querySelector('.timebar') : null;
    function font(px, weight){ return (weight || '400') + ' ' + px + 'px "Microsoft YaHei","Segoe UI",sans-serif'; }
    function plotW(){ return Math.max(10, W - L - R); }
    function X(t){ return L + (t - viewStart) / (viewEnd - viewStart) * plotW(); }
    function setRange(){
      if(!rangeEl) return;
      var span = viewEnd - viewStart;
      var dig = span < 0.1 ? 4 : span < 1 ? 3 : 2;
      rangeEl.textContent = '时间窗口 ' + viewStart.toFixed(dig) + ' – ' + viewEnd.toFixed(dig) + ' µs';
    }
    function fit(){
      var cssW = canvas.getBoundingClientRect().width || 900;
      var dpr = window.devicePixelRatio || 1;
      W = cssW;
      canvas.width = Math.max(1, Math.round(cssW * dpr));
      canvas.height = Math.round(H * dpr);
      canvas.style.height = H + 'px';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    function panel(top, title, groups){
      ctx.fillStyle = '#0f172a';
      ctx.font = font(12, '700');
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(title, L, top - 10);
      var y = top;
      for(var gi = 0; gi < groups.length; gi++){
        var g = groups[gi];
        ctx.fillStyle = '#eef4f8';
        ctx.fillRect(0, y, W, GROUP);
        ctx.fillStyle = COLORS[g.stage] || '#334155';
        ctx.fillRect(8, y + 4, 3, GROUP - 8);
        ctx.fillStyle = '#0f172a';
        ctx.font = font(11, '700');
        ctx.textAlign = 'left';
        ctx.fillText(g.label, 18, y + GROUP - 6);
        y += GROUP;
        for(var ri = 0; ri < g.rows.length; ri++){
          var row = g.rows[ri];
          ctx.fillStyle = '#334155';
          ctx.font = font(10, '400');
          ctx.textAlign = 'left';
          ctx.fillText(row.label, 28, y + ROW - 3);
          for(var bi = 0; bi < row.bars.length; bi++){
            var bar = row.bars[bi];
            var bx0 = Math.max(L, X(bar.start));
            var bx1 = Math.min(W - R, X(bar.end));
            if(bx1 > bx0){
              ctx.fillStyle = COLORS[g.stage] || '#334155';
              ctx.fillRect(bx0, y + 2, Math.max(1, bx1 - bx0), ROW - 5);
            }
          }
          y += ROW;
        }
      }
    }
    function draw(){
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = '#f8fafc';
      ctx.fillRect(0, 0, W, H);
      var span = viewEnd - viewStart;
      var step = niceStep(span);
      var first = Math.ceil(viewStart / step - 1e-9) * step;
      ctx.strokeStyle = '#e2e8f0';
      ctx.lineWidth = 1;
      for(var g = first; g <= viewEnd + step * 1e-6; g += step){
        var gx = X(g);
        if(gx < L - 0.5 || gx > W - R + 0.5) continue;
        ctx.beginPath();
        ctx.moveTo(gx, 20);
        ctx.lineTo(gx, AXIS);
        ctx.stroke();
      }
      panel(TOP1, d.measured_title || '实测 · SYS_CNT 时间戳（8 核 × 4 tile，阶段含 barrier）', d.measured);
      panel(TOP2, d.sim_title || '仿真 · MultiSim 事件日历（8 核 × 4 tile）', d.sim);
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(L, AXIS);
      ctx.lineTo(W - R, AXIS);
      ctx.stroke();
      ctx.font = font(10.5, '400');
      ctx.fillStyle = '#64748b';
      ctx.textAlign = 'center';
      var decimals = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
      for(var a = first; a <= viewEnd + step * 1e-6; a += step){
        var ax = X(a);
        if(ax < L - 0.5 || ax > W - R + 0.5) continue;
        ctx.strokeStyle = '#94a3b8';
        ctx.beginPath();
        ctx.moveTo(ax, AXIS);
        ctx.lineTo(ax, AXIS + 5);
        ctx.stroke();
        ctx.fillText(a.toFixed(decimals), ax, AXIS + 19);
      }
      ctx.textAlign = 'right';
      ctx.fillStyle = '#64748b';
      ctx.fillText('时间 / µs', W - R, AXIS + 19);
      setRange();
    }
    function reset(){ viewStart = 0; viewEnd = d.max_us || 1; draw(); }
    function zoomAt(px, factor){
      var frac = clamp((px - L) / plotW(), 0, 1);
      var span = viewEnd - viewStart;
      var max = d.max_us || 1;
      var minSpan = Math.max(0.02, max / 2000);
      var t = viewStart + frac * span;
      var newSpan = clamp(span * factor, minSpan, max);
      var start = clamp(t - frac * newSpan, 0, max - newSpan);
      viewStart = start;
      viewEnd = start + newSpan;
      draw();
    }
    function centerZoom(f){ zoomAt(L + plotW() / 2, f); }
    function refit(){ fit(); draw(); }
    refit();
    canvas.addEventListener('wheel', function(e){
      var r = canvas.getBoundingClientRect();
      var px = e.clientX - r.left;
      if(px < L || px > W - R || dragging) return;
      e.preventDefault();
      zoomAt(px, Math.exp(e.deltaY * 0.0015));
    }, {passive:false});
    canvas.addEventListener('pointerdown', function(e){
      if(e.button !== 0) return;
      dragging = {x:e.clientX, start:viewStart, end:viewEnd};
      canvas.classList.add('dragging');
      canvas.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    canvas.addEventListener('pointermove', function(e){
      if(!dragging) return;
      var dx = e.clientX - dragging.x;
      var span = dragging.end - dragging.start;
      var max = d.max_us || 1;
      var ns = clamp(dragging.start - dx * span / plotW(), 0, max - span);
      viewStart = ns;
      viewEnd = ns + span;
      draw();
    });
    function endDrag(e){
      if(!dragging) return;
      dragging = null;
      canvas.classList.remove('dragging');
      try{ canvas.releasePointerCapture(e.pointerId); }catch(_){}
    }
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener('dblclick', reset);
    if(bar){
      bar.querySelectorAll('button').forEach(function(b){
        b.addEventListener('click', function(e){
          e.preventDefault();
          var act = b.getAttribute('data-act');
          if(act === 'reset') reset();
          else if(act === 'in') centerZoom(1 / 1.25);
          else if(act === 'out') centerZoom(1.25);
        });
      });
    }
    if(window.ResizeObserver){
      new ResizeObserver(refit).observe(canvas);
    }else{
      window.addEventListener('resize', refit);
    }
  });
})();
"""


def trace_time_figure(case_id, alt, caption):
    return (
        '<figure>'
        '<div class="timebar">'
        '<button type="button" data-act="in" aria-label="放大时间轴">＋</button>'
        '<button type="button" data-act="out" aria-label="缩小时间轴">－</button>'
        '<button type="button" data-act="reset">完整时间轴</button>'
        f'<span class="timerange" data-range="{case_id}"></span>'
        '<span class="zhint">滚轮缩放时间轴 · 拖动平移 · 双击重置</span>'
        '</div>'
        f'<div class="timewrap"><canvas class="tracetime" data-case="{case_id}" '
        f'aria-label="{alt}"></canvas></div>'
        f'<figcaption>{caption}</figcaption>'
        '</figure>'
    )


def read_csv(name):
    with open(ROOT / name, newline='', encoding='utf-8') as f:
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
        groups[r['op']].setdefault(int(r['core']), {}).setdefault(int(r['tile']), {})[r['stage']] = (
            int(r['start_tick']), int(r['end_tick']))
    return groups, ticks_per_us


def trace_compare_svg(c, trace_op, sim_op, groups, ticks_per_us, out, title):
    meas = groups[trace_op]
    stages = ['read', 'mte1', 'mac', 'write'] if sim_op in CUBE else ['read', 'compute', 'write']
    cores = sorted(meas)
    tiles = sorted(next(iter(meas.values())))
    t0 = min(meas[core][tile][stages[0]][0] for core in cores for tile in tiles)
    measured = {}
    for core in cores:
        measured[core] = {}
        for t in tiles:
            measured[core][t] = {}
            for stage in stages:
                a, b = meas[core][t][stage]
                measured[core][t][stage] = ((a - t0) / ticks_per_us, (b - t0) / ticks_per_us)
    s, phases = trace_case(c, sim_op, cores=len(cores), tiles=len(tiles), hot=0, miss=False)
    shift = min(phases[(core, 0)][0] for core in cores)
    sim = {}
    for core in cores:
        sim[core] = {}
        for t in tiles:
            read = phases[(core, 2 * t)]
            write = phases[(core, 2 * t + 1)]
            compute_start = read[1] + c['barrier_ns'] + s.dma
            sim[core][t] = {
                'read': ((read[0] - shift) / 1000, (read[1] - shift) / 1000),
                'write': ((write[0] - shift) / 1000, (write[1] - shift) / 1000),
            }
            if sim_op in CUBE:
                m, k, n = CUBE[sim_op]
                cycles = (c['mmad_start_cycles'] + m * k * n / 4096 * c['mmad_cycles_per_fractal']
                          + c.get('mmad_issue_cycles', 0))
                mte1 = s.read / c['l1_to_l0_GBs'] / 1000
                mac = cycles * 1000 / c['mhz'] / 1000
                pos = (compute_start - shift) / 1000
                sim[core][t]['mte1'] = (pos, pos + mte1)
                sim[core][t]['mac'] = (pos + mte1, pos + mte1 + mac)
            else:
                sim[core][t]['compute'] = ((compute_start - shift) / 1000, (write[0] - shift) / 1000)
    max_us = max([b for c0 in measured.values() for d in c0.values() for a, b in d.values()] +
                 [b for c0 in sim.values() for d in c0.values() for a, b in d.values()])
    max_us = max(max_us, 0.1)
    labels = {'read': '读 / MTE2', 'compute': '计算 / Vector', 'mte1': 'MTE1',
              'mac': 'MAC', 'write': '写 / Fixpipe' if sim_op in CUBE else '写 / MTE3'}
    def make_groups(data):
        groups_out = []
        for stage in stages:
            rows = []
            for core in cores:
                bars = []
                for t in tiles:
                    a, b = data[core][t][stage]
                    if b > a:
                        bars.append({'tile': t, 'start': a, 'end': b})
                rows.append({'label': f'core {core}', 'core': core, 'bars': bars})
            groups_out.append({'stage': stage, 'label': labels[stage], 'rows': rows})
        return groups_out
    payload = {
        'title': title,
        'write_label': '写 / Fixpipe' if sim_op in CUBE else '写 / MTE3',
        'cores': cores,
        'tiles': tiles,
        'stages': stages,
        'measured': make_groups(measured),
        'sim': make_groups(sim),
        'max_us': max_us,
    }
    trace_static_svg(payload, out)
    meas_avg = {
        st: statistics.mean(
            measured[core][t][st][1] - measured[core][t][st][0]
            for core in cores for t in tiles)
        for st in stages
    }
    sim_avg = {
        st: statistics.mean(
            sim[core][t][st][1] - sim[core][t][st][0]
            for core in cores for t in tiles)
        for st in stages
    }
    return meas_avg, sim_avg, payload


def trace_static_svg(payload, out):
    colors = {'read': '#2563eb', 'compute': '#f59e0b', 'mte1': '#7c3aed',
              'mac': '#f59e0b', 'write': '#059669', 'barrier': '#94a3b8'}
    width, left, right = 1180, 150, 24
    group_h, row_h = 24, 16
    top1, gap = 74, 28
    max_us = payload['max_us']
    labels = {g['stage']: g['label'] for g in payload['measured']}
    def panel_h(groups):
        return sum(group_h + len(g['rows']) * row_h for g in groups)
    h1 = panel_h(payload['measured'])
    h2 = panel_h(payload['sim'])
    top2 = top1 + h1 + gap
    axis = top2 + h2 + 12
    height = axis + 36
    plot_w = width - left - right
    def X(v):
        return left + v / max_us * plot_w
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="Microsoft YaHei, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>',
        f'<text x="20" y="28" font-size="18" font-weight="700" fill="#0f172a">'
        f'{payload["title"]}</text>',
        f'<text x="20" y="48" font-size="11.5" fill="#64748b">'
        f'8 cores · 4 tiles · scan · 每个过程组内按 core 0–7 分行；每行画 4 个 tile；'
        f'实测阶段含 barrier，仿真阶段之间为 barrier/DMA 间隔</text>',
    ]
    lx = 650
    for stage in payload['stages']:
        parts.append(f'<rect x="{lx}" y="16" width="13" height="13" rx="3" fill="{colors[stage]}"/>')
        parts.append(f'<text x="{lx+18}" y="27" font-size="11" fill="#334155">{labels[stage]}</text>')
        lx += 125
    for k in range(int(max_us) + 2):
        if k > max_us + 1e-9:
            break
        xx = X(k)
        parts.append(f'<line x1="{xx:.1f}" y1="{top1-10}" x2="{xx:.1f}" y2="{axis}" stroke="#e2e8f0"/>')
    def panel(top, name, groups):
        parts.append(f'<text x="20" y="{top-10}" font-size="13" font-weight="700" fill="#0f172a">{name}</text>')
        y = top
        for g in groups:
            parts.append(f'<rect x="0" y="{y}" width="{width}" height="{group_h}" fill="#eef4f8"/>')
            parts.append(f'<rect x="12" y="{y+4}" width="4" height="{group_h-8}" '
                         f'fill="{colors[g["stage"]]}"/>')
            parts.append(f'<text x="24" y="{y+17}" font-size="12" font-weight="700" '
                         f'fill="#0f172a">{g["label"]}</text>')
            y += group_h
            for row in g['rows']:
                parts.append(f'<text x="56" y="{y+row_h-4}" font-size="10.5" '
                             f'fill="#334155">{row["label"]}</text>')
                for bar in row['bars']:
                    if bar['end'] <= bar['start']:
                        continue
                    x0, x1 = X(bar['start']), X(bar['end'])
                    if x1 - x0 < 0.7:
                        x1 = x0 + 0.7
                    parts.append(
                        f'<rect x="{x0:.1f}" y="{y+2}" width="{x1-x0:.1f}" '
                        f'height="{row_h-5}" fill="{colors[g["stage"]]}">'
                        f'<title>{g["label"]} · {row["label"]} · tile {bar["tile"]} · '
                        f'{bar["start"]:.3f}–{bar["end"]:.3f} µs</title></rect>')
                y += row_h
    panel(top1, '实测 · SYS_CNT 时间戳（8 核 × 4 tile）', payload['measured'])
    panel(top2, '仿真 · MultiSim 事件日历（8 核 × 4 tile）', payload['sim'])
    parts.append(f'<line x1="{left}" y1="{axis}" x2="{width-right}" y2="{axis}" stroke="#94a3b8"/>')
    for k in range(int(max_us) + 2):
        if k > max_us + 1e-9:
            break
        xx = X(k)
        parts.append(f'<line x1="{xx:.1f}" y1="{axis}" x2="{xx:.1f}" y2="{axis+5}" stroke="#94a3b8"/>')
        parts.append(f'<text x="{xx:.1f}" y="{axis+18}" font-size="10.5" fill="#64748b" '
                     f'text-anchor="middle">{k}</text>')
    parts.append(f'<text x="{width-right}" y="{axis+18}" font-size="10.5" fill="#64748b" '
                 f'text-anchor="end">µs</text>')
    parts.append('</svg>')
    (ROOT / out).write_text('\n'.join(parts), encoding='utf-8')


def pipeline_rows():
    rows = read_csv('layer_pipeline.csv')
    return {r['op']: r for r in rows if r['block'] == '1'}


def fused_pipe_table(payload):
    rows = []
    for key in ('mha_bhsd', 'mhc_post'):
        r = payload[key]
        full = r.get('sim_full_stage_us')
        weighted = r.get('sim_weighted_us')
        extra = (
            f'{full:.3f}' if full is not None
            else f'{weighted:.3f}（加权）' if weighted is not None
            else ''
        )
        rows.append(
            f'<tr><td>{r["label"]}</td>'
            f'<td class="num">{r["task_us"]:.3f}</td>'
            f'<td class="num">{r["measured_core0_span_us"]:.3f}</td>'
            f'<td class="num">{r["measured_event_us"]:.3f}</td>'
            f'<td class="num">{r["sim_pipeline_us"]:.3f}</td>'
            f'<td class="num">{extra}</td>'
            f'<td class="num">{r["roofline_us"]:.3f}</td>'
            f'<td class="small">{r["sim_note"]}</td></tr>'
        )
    return ''.join(rows)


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
    trace_payloads = {}
    for trace_op, sim_op, out, title in trace_cases:
        meas_avg, sim_avg, payload = trace_compare_svg(
            c, trace_op, sim_op, trace_groups, ticks_per_us, out, title)
        trace_stats[sim_op] = (meas_avg, sim_avg)
        trace_payloads[trace_op] = payload
    fused_pipe = json.loads(
        (ROOT / 'fused_pipe.json').read_text(encoding='utf-8'))
    trace_payloads.update(fused_pipe)
    trace_json = json.dumps(
        trace_payloads, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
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

    pipeline_figures = '\n'.join([
        trace_time_figure(
            'aiv_sub', 'AIV sub 实测与仿真时间线',
            '图 1　AIV <code>sub</code>：上=实测 SYS_CNT 时间戳，下=仿真事件日历。'
            '每个过程组（读/MTE2、计算/Vector、写/MTE3）占一组行，组内 core 0–7 各一行，'
            '每行画 4 个 tile；蓝=读/MTE2，橙=计算，绿=写/MTE3。'
            '滚轮只缩放横轴时间，拖动平移，双击重置。'),
        trace_time_figure(
            'aiv_sigmoid', 'AIV sigmoid 实测与仿真时间线',
            '图 2　AIV <code>sigmoid</code>：时间轴交互与图 1 相同。每轮计算阶段明显变长，'
            '读/写仍由 MTE2/MTE3 承担；这里仍是 8 个 core × 4 个 tile。'),
        trace_time_figure(
            'aic_bmm128x128x64', 'AIC bmm128x128x64 实测与仿真时间线',
            '图 3　AIC <code>bmm128x128x64</code>：实测阶段为 MTE2 / MTE1 / MAC / Fixpipe；'
            '仿真把模型 compute 拆成 MTE1、MAC 和剩余 barrier。每个过程组内 core 0–7 各一行，'
            '每行 4 个 tile。横轴可滚轮缩放。'),
    ])

    fused_figures = '\n'.join([
        trace_time_figure(
            'mha_bhsd', 'MHA BHSD 内置融合算子实测与仿真流水',
            '图 4　MHA BHSD（<code>FlashAttentionScore</code>）：上=msprof op '
            'PipeTimeline 实测 core0 组，下=MultiSim 单 head 阶段模型。'
            '实测全核 kernel task 11.283 µs；图中 core0 轨迹跨度 13.777 µs；'
            '单 head 仿真 13.523 µs。仿真按 QK→softmax→PV 串行，未模拟'
            '硬件融合 kernel 的跨阶段重叠。'),
        trace_time_figure(
            'mhc_post', 'mHC post 内置融合算子实测与仿真流水',
            '图 5　mHC post（<code>MhcPost</code>）：上=msprof op PipeTimeline '
            '实测 core0 组；下=MultiSim AIV 代理（56×35 个 swiglu 等效 tile，'
            '流式/缺页分支）。当前仓库没有 mHC post 专用融合模型，代理的'
            '读写字节量与实测对齐（192.7 MB vs 189.1 MB），只用于观察流水形状。'),
    ])
    fused_table_rows = fused_pipe_table(fused_pipe)

    cv_summary = read_csv('cv_summary.csv')
    cv_raw = read_csv('cv_measured.csv')
    cv_validation = read_csv('cv_validation.csv')
    complex_summary = read_csv('complex_summary.csv')
    complex_raw = read_csv('complex_measured.csv')
    complex_configs = len({r['op'] for r in complex_raw})
    cv_mape = statistics.mean(abs(float(r['err_block_pct'])) for r in cv_summary)
    cv_all_mape = statistics.mean(abs(float(r['err_all_pct'])) for r in cv_summary)
    cv_max_err = max(float(r['max_abs_err']) for r in cv_validation)
    cv_names = {
        'cv_mm_add': 'mm+add',
        'cv_mm_relu': 'mm+relu',
        'cv_mm_sigmoid': 'mm+sigmoid',
        'cv_mm_tanh': 'mm+tanh',
        'cv_mm_silu': 'mm+silu',
    }
    cv_rows = ''.join(
        f'<tr><td><code>{cv_names.get(r["op"], r["op"])}</code></td>'
        f'<td>{r["blocks"]}</td>'
        f'<td class="num">{float(r["measured_us"]):.3f}</td>'
        f'<td class="num">{float(r["aic_us"]):.3f}</td>'
        f'<td class="num">{float(r["aiv_block_us"]):.3f}</td>'
        f'<td class="num">{float(r["sim_block_us"]):.3f}</td>'
        f'<td class="num">{float(r["err_block_pct"]):+.2f}%</td>'
        f'<td class="num">{float(r["aiv_all_us"]):.3f}</td>'
        f'<td class="num">{float(r["err_all_pct"]):+.2f}%</td></tr>'
        for r in cv_summary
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

    def complex_table():
        out = []
        for r in complex_summary:
            out.append(
                f'<tr><td><code>{r["label"]}</code></td>'
                f'<td class="small">{r["shape"]}</td>'
                f'<td class="small">{r["reference_case"]}</td>'
                f'<td class="num">{float(r["median_us"]):.3f}</td>'
                f'<td class="num">{float(r["roofline_us"]):.3f}</td>'
                f'<td class="num">{float(r["measured_over_roofline"]):.2f}×</td>'
                f'<td class="num">{float(r["compute_us"]):.1f} / {float(r["memory_us"]):.1f}</td>'
                f'</tr>'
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
.grid{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:18px 0}}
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
{TIME_CSS}
@media(max-width:850px){{.grid{{grid-template-columns:repeat(2,1fr)}}}}
</style>
<div class="hero">
  <div class="k">MULTISIM / ASCEND 950PR 9579 / 2026-12-17</div>
  <h1>分层实测、流水与误差分析</h1>
  <p>新增 14 个 AIV 算子、3 个 AIC GEMM 形状、5 个 AIC+AIV CV 融合算子，以及 {complex_configs} 个参考 GTSim 类型的复杂算子（MHA / GQA / Attention Sink / mHC / routed MoE / split-K / MLP）。简单算子每项 5 次预热 + 21 次设备事件采样取平均；复杂算子 10 次预热 + 21 次采样，报告取中位数。报告覆盖核内 / MTE / NoC 代理 / 存储代理 / SoC 总时延，以及历史 128³ 基线的交叉核对。</p>
</div>

<div class="grid">
  <div class="stat"><b>22</b><span>新算子 / 形状 / CV</span></div>
  <div class="stat"><b>{complex_configs}</b><span>复杂算子</span></div>
  <div class="stat"><b>{(len(measured) + len(cv_raw) + len(complex_raw)) // 21}</b><span>测量配置</span></div>
  <div class="stat"><b>{len(measured) + len(cv_raw) + len(complex_raw)}</b><span>正式事件样本</span></div>
  <div class="stat"><b>{mape(soc):.2f}%</b><span>AIV/AIC SoC MAPE</span></div>
  <div class="stat"><b>{cv_mape:.2f}%</b><span>CV 单块模型 MAPE</span></div>
</div>

<section>
<h2>1. 测量环境、协议与设备频率</h2>
<p>服务器 <code>tbe</code> 有 3 张 Ascend 950PR 9579（CANN 9.1.0，NPU 驱动 25.7.rc1）。卡 0 有进程与 Alarm；卡 1 的 <code>curFreq=100 MHz</code>，复跑结果比标称状态慢约 16 倍；本轮固定使用 <code>--device 2</code>。卡 2 空闲时也会降到 100 MHz，测量由 5 次预热触发升频；用仓库内 <code>extended</code> 基线交叉核对，1 核 32 块 contiguous 为 33.15 µs（仓内 34.3 µs），与 1650 MHz 标称结果一致。</p>
<p>每个配置预热 5 次，随后记录 21 次设备流事件，取算术平均（同时保留中位数与原始样本）：每配置 26 次运行，共 {len(measured)} 条简单算子正式样本；复杂算子 {complex_configs} 个配置 × 21 条另见 2.6。每组最后一次输出回读校验：AIV 用 FP32 逐元素，AIC 用 FP16 输入 / FP32 输出逐元素；校验失败则整轮退出。<code>collect.py</code> 检查健康、利用率、进程和 SKU；卡 1 的低频问题促使本轮增加 <code>--device</code> 锁卡参数。</p>
<div class="warn"><b>关键发现：</b>千万不能只看 <code>npu-smi info</code> 的“空闲”就直接测量。空闲频率可能为 100 MHz；必须预热、确认 <code>curFreq</code>，并用同机基线做量级核对。卡 1 的 100 MHz 读数不能用于标定。</div>
</section>

<section>
<h2>2. 新算子与分层耗时（实测）</h2>
<p>下表单位均为 µs。<b>Core</b> 是 1 核 32 块、17 轮与 1 轮差分得到的<b>每 tile 每轮</b>核计算增量，不是整次 kernel；<b>SoC 1c/8c/28c</b> 是 1/8/28 核下整次 kernel 的设备端总时延；NoC 代理 = 8 核热地址 − 1 核热地址；Storage 代理 = 28 核扫描 − 28 核热地址；容量代理仅对 <code>sub</code> / <code>copy</code>（56 核 × 64 块）与 <code>bmm128x128x64</code>（28 核 × 64 块）测量。差分是代理量，不是物理 NoC / L2 计数器。各列的工具、计算式、包含与不包含的时间见 2.1–2.5。</p>
<table><tr><th>算子</th><th>类型</th><th class="num">Core/tile/round</th><th class="num">SoC 1c</th><th class="num">SoC 8c</th><th class="num">SoC 28c</th><th class="num">NoC 代理</th><th class="num">Storage 代理</th><th class="num">容量代理</th></tr>
{measured_table()}
</table>
<p class="small">SoC 1c/8c/28c 均为热地址、1 轮、32 块；容量代理为扫描 − 热地址。capacity 为空表示该算子未做 64 块容量扫描。</p>
<h3>2.1 这些实测数据用什么工具测量</h3>
<div class="note">
<b>直接回答：</b>第 2 节简单算子的耗时来自直接运行在 Ascend 950PR 上的 <b>Ascend C 探针</b>，由 <b>AscendCL 的 device event</b> 计时；第 2.6 节复杂算子改用 <code>torch_npu</code> 的 CANN 内置融合算子/框架 matmul，仍由设备流 event 计时。设备健康、进程、SKU 和频率用 <code>npu-smi</code> 检查；第 3.1 节的管道占用用 CANN 的 <code>msprof</code> 采集；第 3.2／3.3 节的阶段时间线用 <code>trace_probe.asc</code> 中的 <code>GetSystemCycle()</code>（SYS_CNT）时间戳，经校准换算为 ns。NoC、Storage、容量三个“代理”<b>没有</b>对应的物理 NoC / L2 硬件计数器，它们都由整次 kernel 的 event 总时延相减得到。
</div>
<table>
<tr><th>实测内容</th><th>工具 / 接口</th><th>作用与计时边界</th></tr>
<tr><td>第 2 节整次时延与差分、第 4 节 CV 时延</td><td><code>layer_probe.asc</code> / <code>cv_probe</code>，Ascend C kernel；AscendCL <code>aclrtRecordEvent</code> 与 <code>aclrtEventElapsedTime</code></td><td>kernel 在 NPU 上执行；每个配置 5 次预热 + 21 次正式 event 采样，取算术平均。计时窗口覆盖设备端一次 kernel 执行，主机端参数准备、buffer 初始化和结果回读在窗口之外。</td></tr>
<tr><td>设备是否空闲、SKU、频率</td><td><code>npu-smi info</code>、<code>npu-smi info -t board -i</code></td><td>测量前确认设备、进程和 <code>curFreq</code>；卡 2 通过 5 次预热升频到标称状态。它不产生第 2 节的耗时数值。</td></tr>
<tr><td>第 3.1 节管道占用</td><td><code>msprof --aic-metrics=PipeUtilization</code></td><td>AIV 显示 Vector / MTE2 / MTE3 / Scalar，AIC 显示 MAC / MTE1 / MTE2 / Fixpipe / Scalar；这是 profiler 的管道占用，不是逐周期时间线。</td></tr>
<tr><td>第 3.2／3.3 节阶段时间线</td><td><code>trace_probe.asc</code> 的 <code>GetSystemCycle()</code>，即 SYS_CNT</td><td>8 核、4 tile、扫描地址；每阶段后插入 <code>PipeBarrier</code> 再打时间戳。两次校准循环估计 ticks/µs，阶段时间包含阶段后的 barrier，并被强制串行化。</td></tr>
</table>
<p class="small">主要代码与产物：<a href="layer_probe.asc">layer_probe.asc</a>（AIV/AIC 探针，连跑 21 个 event 并回读校验）、<a href="collect.py">collect.py</a>（设备门禁与调用）、<a href="layers.py">layers.py</a>（均值、差分与误差）、<a href="layer_measured.csv">layer_measured.csv</a>（90 个配置 × 21 条正式样本 = 1890 行）、<a href="layer_pipeline.csv">layer_pipeline.csv</a>（msprof 结果）、<a href="trace_ticks.csv">trace_ticks.csv</a> 与 <a href="trace_calibration.csv">trace_calibration.csv</a>（SYS_CNT 时间戳与校准）、<a href="cv_measured.csv">cv_measured.csv</a> 与 <a href="cv_summary.csv">cv_summary.csv</a>（CV 融合 15 个配置 × 21 = 315 行）。</p>

<h3>2.2 每个实测列怎么算、包含哪些时间</h3>
<p>记 <code>T(n, tiles, hot, op, rounds)</code> 为某个配置 21 次设备 event 的算术平均值，单位 µs。第 2 节前述表格各列都是这个 <code>T</code> 的均值或均值之差；<b>不是</b>一次直接测量的“物理层耗时”。第 2.6 节复杂算子改用中位数，见该节口径。</p>
<table>
<tr><th>列</th><th>计算式</th><th>包含哪些时间</th><th>不包含 / 注意</th></tr>
<tr>
<td><b>Core/tile/round</b></td>
<td><code>(T(1,32,hot,op,17) − T(1,32,hot,op,1)) / (16×32)</code></td>
<td>只保留额外的 16 轮、32 个 tile 的增量：每轮一次的 Vector 计算（AIV）或 <code>Mmad</code>（AIC），以及这一轮的 <code>PipeBarrier</code>。复合算子如 sigmoid 的一轮包含多条向量指令和指令间的 barrier。</td>
<td>不包含 launch、MTE2 读、MTE3 / Fixpipe 写、每 tile 固定 barrier、AIC 的 L1→L0 stage 和尾部；<code>copy</code> 没有计算循环、不测 17 轮，因此该列为空。</td>
</tr>
<tr>
<td><b>SoC 1c / 8c / 28c</b></td>
<td><code>T(1/8/28, 32, hot, op, 1)</code></td>
<td>使用 n 个核、32 个 tile、1 轮时，整次 kernel 的设备端总时延：包含启动/调度、MTE2 读、Vector / Cube 计算、MTE3 或 Fixpipe 写、barrier、共享 NoC / HBM 排队以及核间尾部等待。</td>
<td>不是每核时间，也不是将 n 个 1 核时延相加；核数越多总时延不会按核数成倍增加。主机端准备、回读和校验不计入。</td>
</tr>
<tr>
<td><b>NoC 代理</b></td>
<td><code>T(8,32,hot,1) − T(1,32,hot,1)</code></td>
<td>在同一算子、热地址、32 tile、1 轮下，从 1 核增加到 8 核时整次 kernel 多出的时间。包含新增 7 个核自己的读 / 写 / 发射开销，以及它们对共享端口、链路和 HBM 队列的竞争。</td>
<td>不是纯 NoC 路由器时间，也没有读取 NoC 计数器；它还包含随核数变化的尾部与 launch 差异。数值很小或为负时只说明差分接近测量噪声。</td>
</tr>
<tr>
<td><b>Storage 代理</b></td>
<td><code>T(28,32,scan,1) − T(28,32,hot,1)</code></td>
<td>固定 28 核、32 tile、1 轮，只把“每 tile 复用同一地址块”的 hot 换成“每 tile 新地址”的 scan；包含工作集扩大后的 L2 复用下降、外部访存增加和共享存储排队等待。</td>
<td>不是逐缓存行 miss 时间，也不是纯 L2 或纯 HBM 时间；scan 还会带来首次访问新数据的 compulsory miss 等地址模式影响。</td>
</tr>
<tr>
<td><b>容量代理</b></td>
<td><code>T(n,64,scan,1) − T(n,64,hot,1)</code>；n=56 时 op 为 <code>sub</code> / <code>copy</code>，n=28 时 op 为 <code>bmm128x128x64</code></td>
<td>在高核数 × 64 tile 下，scan 相对 hot 的整次 kernel 时延增量；包含工作集大到跨过模型容量包络后增加的额外访存、HBM 排队、暴露等待和尾部。</td>
<td>不是容量本身，也不是 L2 miss 计数器；其它算子没有做该配置，表格留空表示未测，不是 0。</td>
</tr>
</table>
<p>例（当前数据）：<code>abs</code> 的 <code>T(1,32,hot,abs,1)=23.848 µs</code>、<code>T(1,32,hot,abs,17)=86.723 µs</code>，所以 Core = (86.723−23.848)/(16×32) = 0.1228 µs/(tile·round)；NoC 代理 = 26.467−23.848 = 2.619 µs；Storage 代理 = 27.798−27.108 = 0.690 µs。<code>sub</code> 在 56×64 下 scan 250.365 µs、hot 74.374 µs，容量代理 = 175.991 µs。</p>
<p class="small">所以这些列<b>不能相加</b>：Core 是每 tile 每轮的增量，SoC 是整次 kernel 总时延，NoC / Storage / 容量是不同配置之间的差分；<code>Core×tiles×rounds</code> 远小于 SoC 是正常的，因为读、写、启动、barrier 和尾部都不在 Core 里。</p>

<h3>2.3 PipeBarrier 的时间是什么</h3>
<p><code>PipeBarrier&lt;PIPE_ALL&gt;()</code> 是 Ascend C 的<b>流水同步</b>指令：它要求此前已发出的所有流水线指令执行完成，后面的指令才能继续推进；它本身不做算术也不搬数据。因此它的“时间”不是固定的硬件延迟，而是<b>等待已经在流水中的操作排空的时间 + 同步本身的开销</b>，会随前面排队的 Vector / MTE / Cube 工作而变化。</p>
<ul>
<li>它会让本来可以重叠的流水线阶段变成串行；生产 kernel 如果减少不必要的全流水 barrier，往往能释放并行度。</li>
<li>本页的实测中，<code>layer_probe.asc</code> 在每轮计算后执行 <code>PipeBarrier&lt;PIPE_ALL&gt;()</code>，因此 2.2 的 Core 差分包含每轮末尾的 barrier；复合算子内部还有额外的 barrier。</li>
<li><code>trace_probe.asc</code> 在每个阶段后放 barrier 再打 SYS_CNT 时间戳，因此 3.2／3.3 的阶段区间也包含该阶段后的 barrier，而且整个时间线是被强制串行化的，不能当作生产 kernel 的重叠流水。</li>
<li>配置文件 <code>pr9579.json</code> 里的 <code>barrier_ns=20</code> 是 MultiSim 模型中的一个<b>标定常数</b>，用来近似阶段切换的同步成本；它不是本页对 <code>PipeBarrier</code> 指令单独计时得到的物理数值。当前数据集没有“只测 barrier”的隔离实验；要单独得到它，需要成对运行带 / 不带 barrier 的 kernel，或把时间戳紧贴 barrier 前后。</li>
</ul>

<h3>2.4 “工作集跨过容量包络后，scan 相对 hot 增加的耗时”是什么意思</h3>
<p><b>工作集</b>是 kernel 实际需要访问的不同数据量。探针里 <code>hot=1</code> 时每个核反复使用自己固定的同一块 32 KiB 数据；<code>hot=0</code>（scan）时每个 tile 访问新地址，所以核数和 tile 数越大，所有核合起来需要访问的不同数据越多。</p>
<p><b>容量包络</b>是 MultiSim 对 L2 驻留能力的经验描述：L2 配置为 128 MiB，但模型不是“到 128 MiB 就硬切换”，而是用工作集 <code>WS</code>、L2 容量和拟合系数 C、p 给出 resident / streaming 两种服务情形的权重 <code>w = 1 / (1 + (C·L2/WS)^p)</code>。这个渐变的有效容量范围就是本页所说的“容量包络”。AIV 和 AIC 使用各自的 C、p；它属于模型假设和拟合，不是已测得的物理 L2 曲线。</p>
<p>因此，“工作集跨过容量包络后，scan 相对 hot 增加的耗时”指的是：在<b>相同核数、相同 64 个 tile、相同轮数</b>下，分别跑 scan 和 hot 两次，<code>T(scan) − T(hot)</code> 多出来的那部分时间。它近似反映“工作集从能反复驻留、复用，变成需要不断取新数据并排出旧数据”之后，额外付出的访存和排队成本。</p>
<table>
<tr><th>配置</th><th class="num">hot µs</th><th class="num">scan µs</th><th class="num">scan − hot µs</th><th class="num">模型工作集 hot / scan</th></tr>
<tr><td><code>sub</code> 56×64</td><td class="num">74.374</td><td class="num">250.365</td><td class="num">175.991</td><td class="num">5.25 / 336 MiB</td></tr>
<tr><td><code>copy</code> 56×64</td><td class="num">42.115</td><td class="num">158.256</td><td class="num">116.141</td><td class="num">3.5 / 224 MiB</td></tr>
<tr><td><code>bmm128x128x64</code> 28×64</td><td class="num">70.134</td><td class="num">103.269</td><td class="num">33.136</td><td class="num">2.19 / 140 MiB</td></tr>
</table>
<p>这些工作集是 MultiSim 模型的 footprint 估计，不是从硬件计数器读出的 cache 占用；<code>hot</code> 和 <code>scan</code> 的差别也不止“容量”一项（还有新地址的首次访问、地址映射、HBM 队列、运行噪声等），所以该差分只能<b>近似</b>容量效应，不能解释为某个物理 L2 miss 延迟或容量阈值。</p>

<h3>2.5 其它实测字段的计时窗口</h3>
<table>
<tr><th>字段 / 章节</th><th>如何得到</th><th>包含哪些时间</th></tr>
<tr><td>3.1 节“任务 µs”和管道数值</td><td><code>msprof --aic-metrics=PipeUtilization</code> 的 task duration 和各 pipe busy time</td><td>一次 profiling task 的时长；Vector、MTE2、MTE3、Scalar、MAC、MTE1、Fixpipe 等各自的占用时间。各 pipe 可以重叠，条形按这些时间之和归一，所以条形比例不是墙钟时间比例，管道数值之和也可能大于任务时长。它和第 2 节 21 次 event 的统计窗口不是同一个口径。</td></tr>
<tr><td>3.2／3.3 节实测阶段时间线</td><td><code>trace_probe.asc</code> 的 SYS_CNT tick；用 2048 / 8192 次校准循环的斜率换算 ticks/µs（约 1 GHz）</td><td>8 核、4 tile、scan 的 read / compute / write（AIC 还有 MTE1、MAC）阶段区间；每段包含阶段后的 <code>PipeBarrier</code>，且被强制串行化。</td></tr>
<tr><td>第 4 节 CV 实测 µs</td><td><code>cv_probe</code> 的 MIX kernel，AscendCL device event；5 预热 + 21 采样</td><td>1 / 8 / 28 blocks、4 tiles、scan 时，单个 MIX kernel 内的 AIC GEMM、跨核 flag 交接和 AIV 激活的完整设备时延。</td></tr>
<tr><td>第 2.6 节复杂算子</td><td><code>complex_measure.py</code>，<code>torch_npu</code> 的 <code>npu_fusion_attention</code> / <code>npu_mhc_*</code> / <code>npu_grouped_matmul</code> 与 <code>torch.matmul</code>；10 预热 + 21 设备 event，报告取中位数</td><td>MHA/GQA/Attention Sink 是单次内置融合 attention；mHC 是内置 <code>npu_mhc_*</code>；routed MoE 是 3 次 grouped matmul 链；split-K 是 4 次 matmul + 3 次 add 的设备链，SwiGLU MLP 是 3 次 matmul + 激活链。计时窗口覆盖一次调用（或一条链）的设备端执行；主机调度、输入准备、校验和最终同步在窗口之外。</td></tr>
<tr><td>第 2 节的差分列</td><td>同批 <code>layer_measured.csv</code> 的 21 次均值，再由 <code>layers.py</code> 相减</td><td>只有两组已测总时延的差；除 Core 外都保留完整的 launch、访存、计算、barrier、共享竞争和尾部，绝对值之间的差异才是代理量。</td></tr>
</table>
<div class="note"><b>一句话：</b>第 2 节前述表格各列都来自同一个实测 <code>T</code>；SoC 是整次 kernel 总时延，Core 是每 tile 每轮的计算增量，NoC / Storage / 容量是不同配置的差分代理，彼此不能相加。PipeBarrier 是流水同步的等待，不是固定时延；模型中的 20 ns 是标定参数，不是本页直接测出的 PipeBarrier 时间。第 2.6 节复杂算子另用 <code>torch_npu</code> 内置/框架链和中位数，不与这些差分列混用。</div>

<h3 id="complex">2.6 复杂算子（参考 GTSim 类型，950PR 实测）</h3>
<p>前面表格是 17 个自写 Ascend C 小算子和 5 个 CV 融合；这里的 {complex_configs} 个算子对准参考报告的复杂 case 类型：MHA BHSD/BSHD/inference、GQA forward/decode、Attention Sink（含 128-key window）和 split-K 直接采用参考 case 形状；mHC Sinkhorn 是 mHC pre 的单独分量；routed MoE 使用参考的 8×512 预路由分组；SwiGLU MLP 是同类补充。它们用 <code>torch_npu</code> 调用 CANN 内置融合算子或框架 matmul，在卡 2 上 10 次预热、21 次设备 event 采样，取<b>中位数</b>；原始 {len(complex_raw)} 条样本见 <a href="complex_measured.csv">complex_measured.csv</a>，汇总见 <a href="complex_summary.csv">complex_summary.csv</a>。参考 case 名只用于形状/算法对齐，表中时间全部是本机 950PR 的实测。</p>
<p class="small">测量批次：原有 7 个复杂 case 保留上一轮干净的 21 样本 batch；新增 6 个 case 本轮补测。补测期间卡 2 与其他租户共享，个别样本出现 10–50 ms 级排队；每组仍取 21 次中位数，不用均值，短时负载仍可能抬高小算子。</p>
<table>
<tr><th>算子</th><th>形状</th><th>参考 case</th><th class="num">实测 µs</th><th class="num">理论下界 µs</th><th class="num">实测 / 下界</th><th class="num">下界构成 compute / HBM µs</th></tr>
{complex_table()}
</table>
<div class="note"><b>GTSim 源码核对：</b><a href="https://github.com/17801155970/GTSim">GTSim</a> 主分支（克隆时 <code>2dc569a</code>）是 GPU/PPU 的 TileLang 模拟器，不是 AscendC 工程：检索不到 <code>.asc</code>、<code>__aicore__</code> 或 <code>KERNEL_TYPE_*</code> 实现；它提供的是 <code>tests/data/tilelang/...</code> 的 TileLang device TIR（如 <code>mha_inference_ppu</code>、<code>moe_routed</code>、<code>mhc_post</code>、<code>mhc_pre_fuse</code>）和 PPU/H100 模拟器。因此 950PR 侧不能直接编译 GTSim 源码；这里用 CANN/torch_npu 的 AscendC 内置融合算子测量相同形状，参考 case 只用于形状/算法对齐。MHA inference 的参考实现是 split attention + combine，950PR 是单次融合调用；routed MoE 的参考是两段 routed projection/output，缺少真实路由数组，这里用预路由的 8×512 分组复现其两个阶段的输入/输出形状。</div>
<p class="small">“理论下界”不是新的 MultiSim 逐周期仿真，而是 950PR 参数下的 roofline 下界：峰值算力按 <code>28 AIC × 16×16×16 MAC/周期 × 1.65 GHz</code> 计（约 378.5 TFLOP/s），HBM 按 <code>pr9579.json</code> 的 1.6 TB/s，另加 2 µs launch；取 <code>max(compute, memory) + launch</code>。每行的 FLOPs 和最小字节数定义见 <a href="complex_model.py">complex_model.py</a> 与汇总 CSV。MHA/GQA 的下界只计 QK^T+PV，尚未计 softmax、mask 和 flash 分块的额外开销；mHC 下界只计主 GEMM/混合与最小读写。因此该列是偏低的参考线，不是宣称 MultiSim 已经能逐周期预测这些融合算子。</p>
<p>从比例看，mHC post、split-K 和 SwiGLU MLP 离这条粗粒度下界较近；MHA/GQA/Attention Sink 的融合 attention 与小型 Sinkhorn 距离更大。小型/分块 attention 与小矩阵 Sinkhorn 的 launch、softmax、分块调度和 occupancy 不在 roofline 里。这个比例是“离理论峰值多远”的参考，不是第 5 节的 SoC MAPE。</p>
<details>
<summary>为什么这里不用第 2 节的小形状逐块外推？</summary>
<p>第 2 节的 AIC 模型是 128×128×64 单块探针标定的。把大 GEMM 拆成同样的小块再逐块累加，会重复计 A/B 读取，忽略 L1/L2 复用；当前配置下 MLP 的逐块外推约 1045 µs（实测 114.7 µs，约 9.1×），split-K 约 3554 µs（实测 537.9 µs，约 6.6×），GQA 约 297 µs（实测 68.5 µs，约 4.3×）。因此 2.6 只报告实测和 roofline 下界；为复杂算子增加 tile reuse / 多级流水模型仍是下一步，不能用第 5 节的简单算子 MAPE 代替。</p>
</details>
<div class="note"><b>口径：</b>复杂算子的 {complex_configs} 个配置和 {len(complex_raw)} 条样本已计入上方的总配置/样本数，但不计入第 5 节 AIV/AIC SoC MAPE；两者使用的 kernel（自写小探针 vs 内置融合/框架链）不同。MHA/GQA/Attention Sink 使用 <code>npu_fusion_attention</code>，mHC 使用 <code>npu_mhc_*</code>，routed MoE 使用 <code>npu_grouped_matmul</code>，split-K 和 MLP 使用 <code>torch.matmul</code> 链；这些调用的输出均已检查为有限值。</div>
</section>

<section>
<h2>3. 流水：实测管道、实测时间戳与对应仿真时间线</h2>
<h3>3.1 实测 msprof PipeUtilization（1 核）</h3>
<p>由 CANN <code>msprof --aic-metrics=PipeUtilization</code> 采集；AIV 显示 Vector / MTE2 / MTE3 / Scalar，AIC 显示 MAC / MTE1 / MTE2 / Fixpipe / Scalar。各管道可重叠，条形按各管道时间之和归一，只表示占用构成，不是逐周期时序。</p>
<table><tr><th>算子</th><th class="num">任务 µs</th><th>管道构成</th><th>数值</th></tr>{pipe_table(aiv_rows)}</table>
<h3>3.2 实测时间戳流水与对应仿真流水</h3>
<p>实测流水由 <code>trace_probe.asc</code> 在设备上用 <code>GetSystemCycle()</code> 记录：<b>8 核、4 tile、扫描地址</b>，每阶段前后插入 <code>PipeBarrier</code> 以保证时间戳落在阶段边界。两次校准循环（2048 / 8192 次 UB 内 Sub）得到 <b>{ticks_per_us:.1f} ticks/µs</b>（约 1 GHz，1 tick ≈ 1 ns）。因此实测阶段区间包含 barrier 时间，且是<b>串行化的阶段时间线</b>；它不是生产内核的重叠流水。仿真面板为同一算子、<b>8 核、4 tile、scan</b> 地址的事件日历，按首个读阶段对齐；仿真 stage 之间保留 barrier/DMA 空隙，AIC 的计算区拆成 MTE1 + MAC + barrier。</p>
<p>下图每个面板按<b>过程</b>分组：AIV 为 read / compute / write，AIC 为 read / MTE1 / MAC / write；每组内 <b>core 0–7</b> 各占一行，每行画 4 个 tile。因此这里同时画出 8 个核和 4 个 tile；每一行按时间从左到右画该过程在各 tile 上的区间。横轴是时间：在时间线上滚动滚轮会拉伸/压缩横轴时间窗口，拖动画布平移，双击或按钮恢复；行高和纵轴不变。这不是对整张图片做缩放，而是用同一批实测 tick 和仿真事件在浏览器 Canvas 里重绘时间线。</p>
<div class="tracelegend">
  <span><i class="sw" style="background:#2563eb"></i>读 / MTE2</span>
  <span><i class="sw" style="background:#f59e0b"></i>计算 / MAC</span>
  <span><i class="sw" style="background:#7c3aed"></i>MTE1（AIC）</span>
  <span><i class="sw" style="background:#059669"></i>写 / MTE3 / Fixpipe</span>
</div>
{pipeline_figures}
<h3>3.3 阶段平均耗时对照（ns / tile）</h3>
<p>下表为 8 个 core × 4 个 tile 的平均值。实测列含该阶段后的 barrier；仿真列不含 stage 之间的 barrier/DMA，因此应结合图中空隙阅读。AIC 的 MTE1/MAC 在仿真中由模型参数拆出。</p>
<table><tr><th>案例</th><th>阶段</th><th class="num">实测 ns</th><th class="num">仿真 ns</th><th class="num">差 (实测−仿真)</th></tr>
{''.join(trace_stat_rows)}
</table>
<p class="small">层级对应：AIV read = MTE2（GM/NoC/UB 侧），compute = Vector（核/执行单元），write = MTE3（UB→GM）；AIC read = MTE2（GM→L1），MTE1 = L1→L0，MAC = Cube，write = Fixpipe。单位与阶段定义在实测和仿真之间一致；差异主要来自时间戳探针的 barrier 产物、模型对 MTE1/写回的固定开销估计，以及真实流水重叠。</p>

<h3 id="fused-pipe">3.4 内置融合算子 msprof op PipeTimeline 与 MultiSim 仿真</h3>
<p>2.6 的复杂算子耗时是整次 <code>torch_npu</code> 调用窗口的设备 event 中位数；流水形状需要单独的 kernel 级采集。这里在卡 2 上用 <code>msprof op --aic-metrics=PipeTimeline</code> 对内置融合 kernel 做单 kernel replay（<code>--warm-up=0 --launch-count=1</code>），并从 CANN 的 <code>OpBasicInfo.csv</code> 读取 kernel task duration。MHA BHSD 的 <code>FlashAttentionScore</code> task 为 11.283 µs，mHC post 的 <code>MhcPost</code> task 为 121.283 µs。它们与 2.6 的 event 44.938 / 138.924 µs 不是同一口径：event 覆盖整次算子调用并可能包含其它子 kernel/流开销，<code>msprof op</code> 只 replay 被采集的 kernel，因此表中并列保留三个窗口。</p>
<p>PipeTimeline 只捕获 6 个 core group（core0–5）；图 4/5 画 core0 组，SCALAR 行省略。AIC/AIV 各自按管线条目画时间条，组内同一行的条目叠在同一时间轴上。core0 轨迹跨度（13.777 / 109.111 µs）也不是全核 task。MHA 的 core0 组含 1 AIC + 2 AIV；mHC post 是 1 个 AIV core group（2 个 vector core）。</p>
<p>图 4 的仿真用 MultiSim 的 primitive stage 模型，单 head：QK^T 4×<code>bmm128x64x128</code>、softmax 8 个 tile 分到 2 个 AIV、PV 4×<code>bmm128x128x64</code>；阶段间串行拼接，未模拟融合 kernel 的跨阶段重叠。它的 13.523 µs 与实测 core0 跨度 13.777 µs 接近；32-head 全算子 stage 模型为 28.299 µs，仍明显高于 11.283 µs 的 kernel task。</p>
<p>mHC post 当前没有专用 MultiSim 融合模型。图 5 的仿真用 56×35 个 swiglu 等效 AIV tile 作为代理；读写字节量 192.7 MB 与 mHC post 的 189.1 MB 同一量级。mHC post 的 189 MB 工作集远大于 L2，因此取缺页分支；加权模型为 133.620 µs，缺页分支 + 完成尾为 143.224 µs，实测 kernel task 为 121.283 µs。该代理只用于观察 AIV 流水形状，不能当作 mHC post 的精确算子模型。</p>
<div class="tracelegend">
  <span><i class="sw" style="background:#2563eb"></i>MTE2 / 读</span>
  <span><i class="sw" style="background:#7c3aed"></i>MTE1</span>
  <span><i class="sw" style="background:#f59e0b"></i>CUBE / MAC</span>
  <span><i class="sw" style="background:#059669"></i>Fixpipe / 写</span>
  <span><i class="sw" style="background:#e11d48"></i>Vector</span>
  <span><i class="sw" style="background:#0891b2"></i>MTE3 / 写</span>
  <span><i class="sw" style="background:#94a3b8"></i>模型完成尾</span>
</div>
{fused_figures}
<table><tr><th>算子</th><th class="num">实测 kernel task µs</th><th class="num">实测 core0 轨迹 µs</th><th class="num">2.6 event µs</th><th class="num">仿真流水 µs</th><th class="num">仿真全算子/加权 µs</th><th class="num">roofline µs</th><th>说明</th></tr>
{fused_table_rows}
</table>
<p class="small"><b>流水差异：</b>MHA 实测 core0 中 AIC 的 QK/PV（MTE1/CUBE/FIXP）与 AIV 的 Vector/MTE3 在时间上交错，说明融合 kernel 让 AIC/AIV 同窗执行；单 head 仿真严格按 QK→softmax→PV 串行拼接，没有这个重叠，但总量 13.523 µs 与 core0 跨度 13.777 µs 接近。全算子 stage 模型 28.299 µs 高于 kernel task 11.283 µs，说明它把每个 primitive 的 launch 和未重叠资源计入，不能作为融合 kernel 的精确预测。mHC post 实测的 MTE2/Vector/MTE3 在整个 core0 窗口交错，MTE3 被切成大量短条；AIV 代理是规则的 35-tile 读写/计算节奏，并在末尾出现约 143.2 µs 的模型完成尾，缺少 4×4 混合和更细的标量/DMA 结构，所以只能比较“都在跑什么流水”，不能比较逐周期形态。</p>
<p class="small">“仿真流水”取图中 core0 /core-group 切片的模型时间；“仿真全算子/加权”对 MHA 取 28-core/56-AIV 的 QK+softmax+PV stage 合计，对 mHC post 取 56×35 代理的加权模型。仿真当前没有融合 kernel 的指令级调度或 AIC/AIV 跨核重叠模型；MHA 的单 head 切片与实测 core0 接近，不能替代全算子精度结论，mHC post 的代理也仅用于读取流量与 AIV 流水形状。</p>
</section>

<section id="cv">
<h2>4. CV 融合算子（AIC+AIV 单 kernel）</h2>
<p>新增 5 个 CV 融合算子：<code>cv_mm_add</code> / <code>cv_mm_relu</code> / <code>cv_mm_sigmoid</code> / <code>cv_mm_tanh</code> / <code>cv_mm_silu</code>。它们使用 <code>KERNEL_TYPE_MIX_AIC_1_2</code>：每个 block 含 1 个 AIC 和 2 个 AIV；AIC 先做 128×128×64 GEMM 写入 GM 临时区，通过 <code>CrossCoreSetFlag/WaitFlag</code> 交给两个 AIV，各自处理结果的一半行并执行对应 Vector 激活后写回。5 次预热 + 21 次设备事件采样，blocks = 1 / 8 / 28，tiles = 4，扫描地址，卡 2。</p>
<p>仿真拆成 AIC / AIV 两段：AIC 用 <code>predict(bmm128x128x64, blocks, 4)</code>；AIV 用 <code>predict(act, 2, 2)</code>，即单 block 的 2 个 AIV 各承担 2 个满 tile 等价工作量。表中“融合仿真”为 AIC + AIV 单块；<code>cv_mm_add</code> 的 AIV 读写形状用 <code>sub</code> 的 <code>vector_cost</code> 代理。另列“AIV 全核”<code>predict(act, 2*blocks, 2)</code> 作为跨 block 竞争估计。</p>
<table><tr><th>算子</th><th class="num">blocks</th><th class="num">实测 µs</th><th class="num">AIC µs</th><th class="num">AIV 单块 µs</th><th class="num">融合仿真 µs</th><th class="num">误差</th><th class="num">AIV 全核 µs</th><th class="num">全核误差</th></tr>
{cv_rows}
</table>
<p class="small">单块 AIV 模型 MAPE {cv_mape:.2f}%，全核 AIV 竞争模型 MAPE {cv_all_mape:.2f}%；1/8/28 blocks 首末 block 的 GEMM+激活结果与 CPU LUT 参考一致（max abs error {cv_max_err:.3g}）。实测 CV 总时延从 1 block 到 28 blocks 增长约 0.3–0.8 µs，说明当前融合 kernel 的 AIV 阶段对 block 数的增长贡献较小；全核 AIV 模型在高 blocks 明显高估，后续应单独标定 CV 混合任务的 AIV 竞争/服务项。</p>
<div class="note"><b>当前边界：</b>这是一批单 kernel CV 基线，AIC 与 AIV 是块内顺序执行（AIC 全部 tile 完成后 AIV 再执行），尚未做逐 tile 的跨核流水重叠；因此不能把本节的融合时延当作优化后的 CV 流水上限。AIC 读取/写回 GM 和 AIV 的读写已在两段模型中分别计入。</div>
</section>

<section>
<h2>5. 仿真与实测误差</h2>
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
<h2>6. 误差来源分析</h2>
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
<h2>7. 本轮优化内容</h2>
<ul>
<li><b>算子覆盖：</b><code>extended.py</code> 新增 14 个 AIV 算子与 3 个 AIC 形状；<code>layer_probe.asc</code> 实现对应 Ascend C 核与逐元素校验。</li>
<li><b>校准：</b>用 1 核 17 轮差分拟合新 AIV 算子的 <code>vector_cost</code>，写入 <code>pr9579.json</code>；AIC 新形状沿用现有形状公式。</li>
<li><b>hot / scan：</b><code>Stream</code> / <code>predict</code> 增加 <code>hot</code> 参数；热地址工作集按每核单份缓冲计算，便于同实测容量扫描对照。</li>
<li><b>设备门禁：</b><code>collect.py</code> 增加 <code>--device</code> 锁卡；本轮据此避开 100 MHz 的卡 1。</li>
<li><b>测量流水：</b>新增 <code>layer_measured.csv</code>（21 样本原始行）、<code>layer_pipeline.csv</code>（msprof 管道占用）、<code>trace_probe.asc</code> / <code>trace_ticks.csv</code> / <code>trace_calibration.csv</code>（SYS_CNT 实测时间戳）、<code>layers.py</code> / <code>layer_report.py</code>；本页和流水 SVG 可复现。</li>
<li><b>CV 融合：</b>新增 <code>cv_probe_kernel.cpp</code> / <code>cv_probe_host.cpp</code> / <code>build_cv.sh</code>，用 <code>KERNEL_TYPE_MIX_AIC_1_2</code> 实现 <code>cv_mm_add</code> 等 5 个 AIC+AIV 单 kernel 算子；AIC 写 GM 临时区，<code>CrossCoreSetFlag/WaitFlag</code> 交给两个 AIV，再按行做 Vector 激活。</li>
<li><b>交互流水：</b><code>layer_report.py</code> 把三张实测/仿真对照图改成浏览器 Canvas 时间线：滚轮只拉伸/压缩横轴时间窗口，拖动平移，双击或按钮重置；过程组/core 行高不变。时间线显示 8 核 × 4 tile，静态 SVG 仍保留为导出文件。</li>
<li><b>预留：</b><code>multisim.py</code> 与 <code>extended.py</code> 支持可选 <code>mmad_issue_cycles</code>，默认 0；本轮不改变已验证基线。</li>
</ul>
<table><tr><th>新增 vector_cost</th><th class="num">值</th></tr>{vector_rows}</table>
<div class="note"><b>回归：</b>在同一服务器上用当前配置重跑 <code>validate</code>、<code>validate --blind</code>、<code>extended --check</code>、<code>cvbench --test</code> 和 <code>report</code>，输出的数值与提交版本一致（Git 只看到 CSV 行尾差异）；说明新增算子 / hot / 扫描扩展没有改变原有 49 / 52 / 34 / 51 / 51 / 192 路径。32 项 Python 测试通过。</div>
<p class="small">其余配置（端口、链路、tail、exposed、cv_service、原有 vector_cost）未改动；AIC 新形状按现有参数预测。</p>
</section>

<section>
<h2>8. 复现</h2>
<pre># 在 950PR 服务器，使用 1650 MHz 卡 2
source /usr/local/Ascend/cann-9.1.0/set_env.sh
bisheng -O2 --npu-arch=dav-3510 layer_probe.asc -o layer -lascendcl -lruntime -lstdc++ -lm
python3 collect.py layer --device 2
bisheng -O2 --npu-arch=dav-3510 trace_probe.asc -o trace_probe -lascendcl -lruntime -lstdc++ -lm
./trace_probe 2          # 写出 trace_ticks.csv / trace_calibration.csv
bash build_cv.sh
./cv_probe 2             # 写出 cv_measured.csv / cv_validation.csv

# 生成误差与报告（仓库根目录）
python layers.py
python cv_analyze.py
python layer_report.py</pre>
<p>产物：<a href="layer_measured.csv">layer_measured.csv</a>（{len(measured)} 行）、<a href="layer_pipeline.csv">layer_pipeline.csv</a>、<a href="trace_ticks.csv">trace_ticks.csv</a>、<a href="trace_calibration.csv">trace_calibration.csv</a>、<a href="cv_measured.csv">cv_measured.csv</a>（{len(cv_raw)} 行）、<a href="cv_validation.csv">cv_validation.csv</a>、<a href="cv_summary.csv">cv_summary.csv</a>、<a href="layer_results.csv">layer_results.csv</a>、<a href="layer_summary.csv">layer_summary.csv</a>、<a href="trace_compare_aiv_sub.svg">AIV sub 对照</a>、<a href="trace_compare_aiv_sigmoid.svg">AIV sigmoid 对照</a>、<a href="trace_compare_aic.svg">AIC 对照</a>。</p>
<p class="small">参考格式：<a href="https://github.com/wang-chonghao/GTSim/tree/main/result">GTSim result</a> 的按算子/逐 tile 报告组织方式；本页数据来自 950PR 9579 实机，不是 GTSim 结果。</p>
</section>
<section id="qa">
<h2>9. Q&amp;A：核数差分、8 核 × 4 tile 与误差抵消</h2>
<h3>Q1　SoC 1c / 8c / 28c 和 NoC 代理差在哪？</h3>
<p>它们不是两种独立的 NoC 测量，而是<b>同一次 32 tile、1 轮、热地址测量的不同写法</b>：SoC 1c/8c/28c 是绝对总时延；NoC 代理是其中 8 核与 1 核两个总时延的差。看下面的关系就清楚了：</p>
<table>
<tr><th>量</th><th>配置</th><th>含义 / 关系</th></tr>
<tr><td>SoC 1c</td><td><code>T(1,32,hot,1)</code></td><td>1 核整次 kernel 的总时延，记为 A</td></tr>
<tr><td>SoC 8c</td><td><code>T(8,32,hot,1)</code></td><td>8 核整次 kernel 的总时延，记为 B</td></tr>
<tr><td>NoC 代理</td><td><code>B − A</code></td><td>直接由 SoC 8c 和 SoC 1c 相减，<b>不是第三次独立测量</b></td></tr>
<tr><td>SoC 28c</td><td><code>T(28,32,hot,1)</code></td><td>28 核整次 kernel 的总时延，记为 C；它不进入 NoC 代理的计算</td></tr>
</table>
<p>所以 NoC 代理和“8 核相比 1 核增加的时间”看起来一样，是因为它本来就是这个差值。它们一个是总时延，一个是总时延的增量，不能相加（否则会重复计算）。例如 <code>reciprocal</code> 热地址下：SoC 1c = 27.929 µs，SoC 8c = 28.046 µs，NoC 代理 = 0.117 µs；而 SoC 28c = 29.013 µs 与这个 0.117 µs 无关。NoC 代理也只覆盖 1→8 核这一档；报告没有单独给出 1→28 核的代理列。</p>
<p>另外一个关键点：这里的“NoC”仍是<b>代理</b>。差值里包含新增 7 个核自己的读 / 写 / 发射开销、共享端口 / 链路 / HBM 队列的竞争，以及随核数变化的尾部；它不是某个路由器的物理时延，也不是硬件计数器读数。</p>

<h3>Q2　实测时间线里的 8 个 core 和 4 个 tile 是什么？为什么滚轮不是缩放图片了？</h3>
<p>之前版本只取 core 0，目的是先核对单核阶段成本；本轮改为 <b>8 个核</b>。探针以 <code>8 cores、tiles=4、scan</code> 运行，<a href="trace_ticks.csv"><code>trace_ticks.csv</code></a> 增加了 <code>core</code> 列。每张图按过程分组：AIV 是 read / compute / write，AIC 是 read / MTE1 / MAC / write；每组内 core 0–7 各一行，每行仍画 4 个 tile（4 个 32 KiB 数据块）。因此你看到的是 <b>8 个核 × 4 个 tile</b>，不是“4 个 tile 都来自一个核”，也不是 4 次重复实验。仿真值由 MultiSim 的事件队列以同样的 8 核、4 tile、scan 条件导出。</p>
<p>之前的图只是把一张静态 SVG 图片整体放大、缩小，因此条带高度、文字和横轴一起被缩放。现在三张实测/仿真对照图已改成浏览器 Canvas 绘制的时间线：<b>滚轮只改变横轴的时间窗口</b>（以鼠标所在时刻为中心拉伸或压缩时间轴），拖动只平移时间窗口，双击或按钮恢复完整时间轴；行高、纵轴标签和“过程组 → core 0–7”的排列保持不变。图 1–3 的静态 SVG 仍作为导出文件保留在复现产物中，但页面中的主要交互不再缩放整张图片。</p>

<h3>Q3　SoC 误差小、proxy 误差大：SoC 时间包含 proxy 吗？是不是高层掩盖了低层？</h3>
<p>先把“包含”说精确：对于同一组核数 / tile / 地址模式，<b>总时延当然包含所有实际发生的等待与竞争</b>，而且数值上满足：</p>
<ul>
<li><code>SoC 8c = SoC 1c + NoC 代理</code>（所以 8c 总时延按构造包含 1→8 核的增量；SoC 1c 不包含它）。</li>
<li><code>SoC 28c scan = SoC 28c hot + Storage 代理</code>（所以是 scan 的总时延包含存储差异；表中的 SoC 28c 是 hot，不包含 scan−hot 这个 Storage 代理）。</li>
<li>容量代理同理：它属于高核数 ×64 块配置的 scan−hot 差，不是表中 SoC 1c/8c/28c 热地址列的一部分。</li>
</ul>
<p><b>是的，总时延误差可能掩盖代理误差</b>，但机制不是“SoC 是一个叫高层的独立物理层”，而是误差相加时的<b>抵消</b>和<b>分母效应</b>。以 <code>reciprocal</code> 为例：</p>
<table>
<tr><th>量</th><th class="num">实测 µs</th><th class="num">仿真 µs</th><th class="num">误差（仿真−实测）µs</th><th class="num">相对误差</th></tr>
<tr><td>SoC 1c</td><td class="num">27.929</td><td class="num">26.005</td><td class="num">-1.924</td><td class="num">-6.89%</td></tr>
<tr><td>NoC 代理（8c−1c）</td><td class="num">0.117</td><td class="num">3.761</td><td class="num">+3.644</td><td class="num">—</td></tr>
<tr><td>SoC 8c</td><td class="num">28.046</td><td class="num">29.765</td><td class="num">+1.720</td><td class="num">+6.13%</td></tr>
<tr><td>SoC 28c hot</td><td class="num">29.013</td><td class="num">31.694</td><td class="num">+2.682</td><td class="num">+9.24%</td></tr>
<tr><td>Storage 代理（28c scan−hot）</td><td class="num">0.166</td><td class="num">1.193</td><td class="num">+1.027</td><td class="num">—</td></tr>
<tr><td>SoC 28c scan</td><td class="num">29.179</td><td class="num">32.887</td><td class="num">+3.708</td><td class="num">+12.71%</td></tr>
</table>
<p>看 8c：<code>误差(SoC 8c) = 误差(SoC 1c) + 误差(NoC) = (−1.924) + (+3.644) = +1.720 µs</code>。NoC 代理高估了 3.644 µs，但 SoC 1c 又低估了 1.924 µs，两者在 8c 总和里抵消了一部分，所以 8c 的相对误差只有 6.13%。这个“小”不能说明 NoC 代理准确。</p>
<p>看 Storage：<code>误差(scan) = 误差(hot) + 误差(Storage) = (+2.682) + (+1.027) = +3.708 µs</code>，这里没有抵消；但 1.027 µs 只占 29.179 µs 总时延约 3.5%，而它的相对误差看起来很大，是因为实测增量只有 0.166 µs。报告因此对 NoC / Storage / 容量误差只报<b>绝对 µs</b>，不对这些接近零的差分硬报百分比。</p>
<div class="note"><b>结论：</b>SoC 是整次 kernel 的实测总时延；NoC / Storage / 容量是不同配置总时延的差分代理，不是独立层级。总时延误差可能因正负误差抵消而变小，也可能因分母很大而显得小；因此 SoC 误差小不等于低层代理准确，必须同时看绝对 µs 的 proxy 误差。</div>
</section>
<script id="trace-payload" type="application/json">{trace_json}</script>
<script>
{TIME_JS}
</script>
'''
    (ROOT / 'layer_report.html').write_text(html, encoding='utf-8')
    print('wrote layer_report.html')


if __name__ == '__main__':
    main()
