"""Deterministic nanosecond event model. GB/s = bytes/ns."""
import csv
import json
import heapq
import time
import argparse
from functools import lru_cache
from collections import defaultdict
from pathlib import Path

TILE = 8192 * 4
KEY = ['cores','tiles','hot','op','rounds']


@lru_cache(None)
def route(src, dst, width):
    edges = []
    for step in (1, width):
        target = src // width * width + dst % width if step == 1 else dst
        while src != target:
            nxt = src + (step if target > src else -step)
            edges.append((src, nxt))
            src = nxt
    return tuple(edges)


class Fabric:
    """Atomic circuit reservation per chunk. All resources released after injection."""
    def __init__(self, cfg, miss):
        self.c = cfg
        self.miss = miss
        self.free = defaultdict(float)
        self.stats = defaultdict(float)
        self.events = []
        self.ticket = 0

    def post(self, at, lane, phase, chunk):
        self.ticket += 1
        heapq.heappush(self.events, (at, self.ticket, lane, phase, chunk))

    def transfer(self, now, lane, write, index):
        c = self.c
        group = lane // c['lanes']
        port = c['ports'][index % len(c['ports'])]
        edges = route(group, port, c['columns']) if write else route(port, group, c['columns'])
        rate = c['group_write_GBs' if write else 'group_read_GBs']
        resources = [('group', group, write), ('port', port)]
        rate = min(rate, c['port_GBs'])
        if edges:
            resources.extend(edges)
            rate = min(rate, c['link_GBs'])
        if self.miss:
            resources.append(('mem', port))
            rate = min(rate, c['hbm_GBs']/len(c['ports']))
        # Pipelined resources have distinct occupancy, common admission time.
        start = now
        cause = None
        for res in resources:
            if self.free[res] > start:
                start, cause = self.free[res], res
        b = c['burst']
        for res in resources:
            kind = res[0]
            bw = (c['port_GBs'] if kind == 'port' else
                  c['hbm_GBs']/len(c['ports']) if kind == 'mem' else
                  c['group_write_GBs' if write else 'group_read_GBs'] if kind == 'group'
                  else c['link_GBs'])
            self.free[res] = start + b/bw
        if cause:
            label = cause[0] if isinstance(cause[0], str) else 'link'
            self.stats[label+'_wait_ns'] += start-now
        self.stats['bytes'] += b
        self.stats['byte_hops'] += b*len(edges)
        if self.miss:
            self.stats['hbm_bytes'] += b
        return start+b/rate, len(edges)*c['hop_ns']

    def kernel(self, at, n, tiles, rounds):
        c = self.c
        chunks = TILE // c['burst']
        compute = rounds*(TILE/c['vector_bytes']*c['cycles_per_repeat']*1000/c['mhz']
                          + c['barrier_ns'])
        self.stats['compute_ns_per_lane'] += compute*tiles
        done = [0.0]*n
        for lane in range(n):
            self.post(at+c['launch_ns']+c['dma_ns'], lane, 0, 0)
        while self.events:
            now, _, lane, phase, i = heapq.heappop(self.events)
            write = phase % 2
            # Rotate stripes between lanes, operands and successive tiles.
            index = lane + i + phase//2
            end, flight = self.transfer(now, lane, write, index)
            done[lane] = max(done[lane], end+flight)
            if i+1 < (1 if write else 2)*chunks:
                self.post(end, lane, phase, i+1)
            elif phase+1 < tiles*2:
                delay = c['barrier_ns'] + c['dma_ns'] + (0 if write else compute)
                self.post(done[lane]+delay, lane, phase+1, 0)
        return max(done)+c['barrier_ns']


def simulate(c, cores, tiles, hot, op, rounds):
    if not (1 <= cores <= c['groups']*c['lanes'] and tiles > 0 and rounds > 0
            and op in ('add','mul','chain') and hot in (0,1)
            and (op=='add' or rounds==1)):
        raise ValueError('unsupported workload')
    if 3*TILE > c['ub_kib']*1024 or TILE % c['burst'] or not c['ports']:
        raise ValueError('invalid tile or fabric')
    footprint = cores*(1 if hot else tiles)*TILE*(4 if op=='chain' else 3)
    f = Fabric(c, footprint > c['l2_mib']*2**20)
    end = f.kernel(0, cores, tiles, rounds)
    if op == 'chain':
        end = f.kernel(end, cores, tiles, 1)
    return dict(us=end/1000, **f.stats)


def suite():
    for n in (1,8,28,56):
        for hot in (1,0):
            for op in ('add','mul','chain'):
                for rounds in ((1,17,65) if hot and op=='add' else (1,)):
                    yield n,128,hot,op,rounds


def run(cfg, output):
    t = time.perf_counter()
    fields = KEY + ['us','bytes','hbm_bytes','byte_hops','compute_ns_per_lane',
                    'group_wait_ns','port_wait_ns','link_wait_ns','mem_wait_ns']
    with open(output,'w',newline='') as out:
        w = csv.DictWriter(out,fields,restval=0)
        w.writeheader()
        for case in suite():
            w.writerow(dict(zip(KEY,case), **simulate(cfg,*case)))
    print(f'32 cases in {time.perf_counter()-t:.3f} s')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='pr9579.json')
    p.add_argument('--output',default='prediction.csv')
    a = p.parse_args()
    run(json.loads(Path(a.config).read_text()),a.output)
