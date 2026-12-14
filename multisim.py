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
        group = lane if self.cube else lane // c['lanes']
        port = c['ports'][index % len(c['ports'])]
        edges = route(group, port, c['columns']) if write else route(port, group, c['columns'])
        rate = self.group_bw[write]
        resources = [('group', group, write), ('port', port)]
        rate = min(rate, c['port_GBs'], self.lane_bw[write])
        if edges:
            resources.extend(edges)
            rate = min(rate, c['link_GBs'])
        if self.miss:
            resources.append(('mem', 0))
            rate = min(rate, c['hbm_GBs'])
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
                  c['hbm_GBs'] if kind == 'mem' else
                  self.group_bw[write] if kind == 'group'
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

    def kernel(self, at, n, tiles, rounds, kind='binary'):
        c = self.c
        self.cube = kind == 'cube'
        if self.cube:
            # 128x128 FP16 A/B in NZ layout, FP32 result in ND layout.
            if min(c['l1_kib'], c['l0c_kib']) < 64 or min(c['l0a_kib'],c['l0b_kib']) < 32:
                raise ValueError('cube tile exceeds local memory')
            self.group_bw = self.lane_bw = (c['cube_read_GBs'],
                c['cube_miss_write_GBs' if self.miss else 'cube_write_GBs'])
            cycles = c['mmad_start_cycles'] + (128//16)**3*c['mmad_cycles_per_fractal']
            compute = rounds*(cycles*1000/c['mhz'] + c['barrier_ns'])
            stage = 2*TILE/c['l1_to_l0_GBs'] + c['barrier_ns']
            self.stats['l1_l0_ns_per_lane'] += stage*tiles
        else:
            self.group_bw = c['group_read_GBs'],c['group_write_GBs']
            self.lane_bw = c['lane_read_GBs'],c['lane_write_GBs']
            width = TILE if kind=='binary' else 2*TILE
            if 2*width > c['ub_kib']*1024:
                raise ValueError('vector tile exceeds UB')
            compute = rounds*(width/c['vector_bytes']*c['cycles_per_repeat']*1000/c['mhz']
                              + c['barrier_ns'])
            stage = 0
        chunks = (2*TILE//c['burst'], (1 if kind=='binary' else 2)*TILE//c['burst'])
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
            if i+1 < chunks[write]:
                self.post(end, lane, phase, i+1)
            elif phase+1 < tiles*2:
                delay = c['barrier_ns'] + c['dma_ns'] + (0 if write else compute+stage)
                self.post(done[lane]+delay, lane, phase+1, 0)
        return max(done)+c['barrier_ns']


def simulate(c, cores, tiles, hot, op, rounds):
    cube = op in ('mm','mm_add')
    limit = c['groups'] if cube else c['groups']*c['lanes']
    if not (1 <= cores <= limit and tiles > 0 and rounds > 0
            and op in ('add','mul','chain','mm','mm_add') and hot in (0,1)
            and (op in ('add','mm') or rounds==1)):
        raise ValueError('unsupported workload')
    if 3*TILE > c['ub_kib']*1024 or TILE % c['burst'] or not c['ports']:
        raise ValueError('invalid tile or fabric')
    footprint = cores*(1 if hot else tiles)*TILE*(4 if op=='chain' else 3)
    if cube:
        footprint = cores*(1 if hot else tiles)*TILE*(6 if op=='mm_add' else 4)
    f = Fabric(c, footprint >= c['l2_mib']*2**20)
    if cube:
        end = f.kernel(0, cores, tiles, rounds, 'cube')
        if op=='mm_add':
            end = f.kernel(end, cores, tiles, 1, 'twice')
        return dict(us=end/1000, **f.stats)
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


def cube_suite():
    for n in (1,8,16,28):
        for hot in (1,0):
            yield n,64,hot,'mm',1
            if n==1 and hot:
                yield n,64,hot,'mm',17
            yield n,64,hot,'mm_add',1


def run(cfg, output):
    t = time.perf_counter()
    fields = KEY + ['us','bytes','hbm_bytes','byte_hops','compute_ns_per_lane',
                    'l1_l0_ns_per_lane','group_wait_ns','port_wait_ns','link_wait_ns','mem_wait_ns']
    with open(output,'w',newline='') as out:
        w = csv.DictWriter(out,fields,restval=0)
        w.writeheader()
        for case in (*suite(), *cube_suite()):
            w.writerow(dict(zip(KEY,case), **simulate(cfg,*case)))
    print(f'49 cases in {time.perf_counter()-t:.3f} s')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='pr9579.json')
    p.add_argument('--output',default='prediction.csv')
    a = p.parse_args()
    run(json.loads(Path(a.config).read_text()),a.output)
