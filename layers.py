"""Analyze the new 950PR operator suite against the calibrated model."""
import csv
import heapq
import json
import statistics
from collections import defaultdict
from pathlib import Path

from extended import CUBE, NEW_OPS, Stream, TILE, UNARY, predict


def load_measured(path='layer_measured.csv'):
    groups = defaultdict(list)
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            key = (int(row['cores']), int(row['tiles']), int(row['hot']),
                   row['op'], int(row['rounds']))
            groups[key].append(float(row['us']))
    return groups


def avg(groups, *key):
    values = groups.get(key)
    return statistics.mean(values) if values else None


def core_predicted(c, op):
    if op in CUBE:
        m, k, n = CUBE[op]
        cycles = (c['mmad_start_cycles'] + m * k * n / 4096 * c['mmad_cycles_per_fractal']
                  + c.get('mmad_issue_cycles', 0))
        return (cycles * 1000 / c['mhz'] + c['barrier_ns']) / 1000
    cost = c.get('vector_cost', {}).get(op, 1)
    return cost * (TILE / c['vector_bytes'] * c['cycles_per_repeat'] * 1000 / c['mhz']
                   + c['barrier_ns']) / 1000


def capacity_keys(op):
    if op in ('sub', 'copy'):
        return (56, 64)
    if op == 'bmm128x128x64':
        return (28, 64)
    return None


def trace_case(c, op, cores=1, tiles=4, hot=1, miss=False):
    """Replay one stream and return the per-core read/compute/write windows."""
    s = Stream(c, miss, cores, tiles, op, hot=hot)
    events = []
    free = defaultdict(float)
    s.start = 0
    s.free = free
    ticket = 0
    for lane in range(cores):
        ticket += 1
        heapq.heappush(events, (c['launch_ns'] + s.dma, ticket, lane, 0, 0))
    phases = {}
    while events:
        now, _, lane, phase, i = heapq.heappop(events)
        write = phase % 2
        end, flight = s.transfer(now, lane, write, s.stripe(lane, phase, i))
        s.done[lane] = max(s.done[lane], end + flight)
        rec = phases.setdefault((lane, phase), [now, 0.0])
        rec[0] = min(rec[0], now)
        rec[1] = max(rec[1], end + flight)
        if i + 1 < s.chunks[write]:
            at, i = end, i + 1
        elif phase + 1 < 2 * s.tiles:
            at = s.done[lane] + c['barrier_ns'] + s.dma + (0 if write else s.math)
            phase, i = phase + 1, 0
        else:
            continue
        ticket += 1
        heapq.heappush(events, (at, ticket, lane, phase, i))
    return s, phases


def build(c):
    groups = load_measured()
    results = []
    summary = []

    def add(metric, op, cores, tiles, hot, measured, predicted, rounds=1):
        if measured is None:
            return
        err = predicted - measured
        pct = 100 * err / measured if measured > 1e-9 else None
        results.append([metric, op, cores, tiles, hot, rounds, measured,
                        predicted, err, '' if pct is None else round(pct, 4)])

    # Every measured total-latency case (rounds=1).
    for key in sorted(groups):
        n, t, h, op, r = key
        if r != 1:
            continue
        measured = avg(groups, *key)
        predicted = predict(c, n, t, op, hot=h)['us']
        add('SoC', op, n, t, h, measured, predicted)

    # Derived per-tile / per-layer metrics.
    for op in NEW_OPS:
        one = avg(groups, 1, 32, 1, op, 1)
        eight = avg(groups, 8, 32, 1, op, 1)
        high = avg(groups, 28, 32, 1, op, 1)
        scan = avg(groups, 28, 32, 0, op, 1)
        p_one = predict(c, 1, 32, op, hot=1)['us']
        p_eight = predict(c, 8, 32, op, hot=1)['us']
        p_high = predict(c, 28, 32, op, hot=1)['us']
        p_scan = predict(c, 28, 32, op, hot=0)['us']
        if eight is not None and one is not None:
            add('NoC_proxy', op, 8, 32, 1, eight - one, p_eight - p_one)
        if scan is not None and high is not None:
            add('Storage_proxy', op, 28, 32, 0, scan - high, p_scan - p_high)
        rounds17 = avg(groups, 1, 32, 1, op, 17)
        if rounds17 is not None and one is not None:
            measured_core = (rounds17 - one) / (16 * 32)
            add('Core', op, 1, 32, 1, measured_core, core_predicted(c, op), rounds=17)
        cap = capacity_keys(op)
        if cap is not None:
            n, t = cap
            ch = avg(groups, n, t, 1, op, 1)
            cs = avg(groups, n, t, 0, op, 1)
            ph = predict(c, n, t, op, hot=1)['us']
            ps = predict(c, n, t, op, hot=0)['us']
            add('Capacity_proxy', op, n, t, 0, cs - ch, ps - ph)
        # Per-operator summary.
        totals = [r for r in results if r[0] == 'SoC' and r[1] == op and r[9] != '']
        mape = statistics.mean(abs(float(r[9])) for r in totals) if totals else None
        core = [r for r in results if r[0] == 'Core' and r[1] == op] or [None]
        noc = [r for r in results if r[0] == 'NoC_proxy' and r[1] == op] or [None]
        storage = [r for r in results if r[0] == 'Storage_proxy' and r[1] == op] or [None]
        capacity = [r for r in results if r[0] == 'Capacity_proxy' and r[1] == op] or [None]
        summary.append([
            op, len(totals), '' if mape is None else round(mape, 4),
            '' if core[0] is None else round(core[0][9], 4),
            '' if noc[0] is None else round(noc[0][8], 4),
            '' if storage[0] is None else round(storage[0][8], 4),
            '' if capacity[0] is None else round(capacity[0][8], 4),
        ])

    with open('layer_results.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'op', 'cores', 'tiles', 'hot', 'rounds',
                    'measured_us', 'predicted_us', 'error_us', 'error_pct'])
        w.writerows(results)
    with open('layer_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['op', 'soc_cases', 'soc_mape', 'core_mape',
                    'noc_error_us', 'storage_error_us', 'capacity_error_us'])
        w.writerows(summary)

    print('soc cases', sum(1 for r in results if r[0] == 'SoC'))
    print('core', sum(1 for r in results if r[0] == 'Core'))
    print('NoC', sum(1 for r in results if r[0] == 'NoC_proxy'))
    print('storage', sum(1 for r in results if r[0] == 'Storage_proxy'))
    print('capacity', sum(1 for r in results if r[0] == 'Capacity_proxy'))
    print('SoC MAPE %', round(statistics.mean(
        abs(float(r[9])) for r in results if r[0] == 'SoC' and r[9] != ''), 2))


def main():
    c = json.loads(Path('pr9579.json').read_text())
    build(c)
    print('wrote layer_results.csv and layer_summary.csv')


if __name__ == '__main__':
    main()
