"""Deterministic nanosecond event model. GB/s = bytes/ns."""
import csv
import math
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
        # Cube Fixpipe and vector MTE3 have distinct egress interfaces.
        resources = [('group', group, write, self.cube) if write else ('group',group,write),
                     ('port', port)]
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
            cycles = (c['mmad_start_cycles'] + (128//16)**3*c['mmad_cycles_per_fractal']
                      + c.get('mmad_issue_cycles',0))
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
        dma = c.get('cube_dma_ns', c['dma_ns']) if self.cube else c['dma_ns']
        done = [0.0]*n
        for lane in range(n):
            self.post(at+c['launch_ns']+dma, lane, 0, 0)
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
                delay = c['barrier_ns'] + dma + (0 if write else compute+stage)
                self.post(done[lane]+delay, lane, phase+1, 0)
        finish = max(done)+c['barrier_ns']
        if 'fanout_scale' not in c:
            return finish
        # Residual completion cost after explicit mesh arbitration. This models
        # the device-visible tail, not extra traffic or a physical hop delay.
        prefix = 'cube' if self.cube else 'vector'
        tail = c[prefix+'_fanout_ns'] * (-math.expm1(-(n-1)/c['fanout_scale']))
        if not self.cube:
            tail += c['vector_lane_ns']*(n-1)
            tail += c.get('vector_launch_tail_ns',0)*(-math.expm1(-(n-1)/2))/tiles
        exposed = 0
        if self.miss:
            exposed = c[prefix+'_exposed_ns']
            if not self.cube:
                # Hide some memory latency behind bandwidth-limited service.
                pressure = n * 3*TILE/(c['hbm_GBs']*1000)
                exposed /= 1+(pressure/2.5)**3
        self.stats['completion_ns'] += tiles*tail
        self.stats['exposed_ns'] += tiles*exposed
        return finish + tiles*(tail+exposed)


def miss_weight(c, footprint, cube=False):
    capacity = c['l2_mib']*2**20
    if 'half_miss_ratio' not in c or not capacity:
        return float(footprint >= capacity)
    # Mixture of resident and streaming service envelopes, not a hardware counter.
    prefix = 'cube' if cube else 'vector'
    center = c.get(prefix+'_half_miss_ratio',c['half_miss_ratio'])
    power = c.get(prefix+'_residency_exponent',c['residency_exponent'])
    return 1/(1+(capacity*center/footprint)**power)


def simulate(c, cores, tiles, hot, op, rounds, *, _cache=None):
    cube = op in ('mm','mm_add')
    limit = c['groups'] if cube else c['groups']*c['lanes']
    if not (1 <= cores <= limit and tiles > 0 and rounds > 0
            and op in ('add','mul','chain','mm','mm_add') and hot in (0,1)
            and (op in ('add','mm') or rounds==1)):
        raise ValueError('unsupported workload')
    if (not cube and 3*TILE > c['ub_kib']*1024 or c['burst']<=0 or
            TILE % c['burst'] or not c['ports'] or c['columns']<1 or
            any(not 0<=p<c['groups'] for p in c['ports']) or c['l2_mib']<0 or
            any(c[k]<=0 for k in ('mhz','vector_bytes','hbm_GBs','link_GBs','port_GBs'))):
        raise ValueError('invalid tile or fabric')
    footprint = cores*(1 if hot else tiles)*TILE*(4 if op=='chain' else 3)
    if cube:
        footprint = cores*(1 if hot else tiles)*TILE*(6 if op=='mm_add' else 4)
    weight = miss_weight(c,footprint,cube)
    result = defaultdict(float)
    for miss,prob in ((False,1-weight),(True,weight)):
        if not prob:
            continue
        # Only the mixture weight depends on hot vs scan. Add and Mul
        # have identical timing in this model. Cache within one fixed config.
        key = (miss,cores,tiles,'add' if op=='mul' else op,rounds)
        if _cache is not None and key in _cache:
            end,stats = _cache[key]
        else:
            f = Fabric(c,miss)
            end = f.kernel(0, cores, tiles, rounds, 'cube' if cube else 'binary')
            if op in ('mm_add','chain'):
                end = f.kernel(end, cores, tiles, 1, 'twice' if cube else 'binary')
            stats = dict(f.stats)
            if _cache is not None:
                _cache[key] = end,stats
        result['us'] += prob*end/1000
        for k,v in stats.items():
            if k in ('bytes','byte_hops'):
                # Both service regimes execute the same transfers and routes.
                result[k] = int(v)
            else:
                result[k] += prob*v
    return dict(result, miss_weight=weight)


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


def run(cfg, output, smoke=False):
    t = time.perf_counter()
    fields = KEY + ['us','miss_weight','completion_ns','exposed_ns','bytes','hbm_bytes','byte_hops','compute_ns_per_lane',
                    'l1_l0_ns_per_lane','group_wait_ns','port_wait_ns','link_wait_ns','mem_wait_ns']
    with open(output,'w',newline='') as out:
        w = csv.DictWriter(out,fields,restval=0)
        w.writeheader()
        cache = {}
        cases = (*suite(), *cube_suite())
        if smoke:
            cases = [(2,2,0,op,1) for op in ('add','mul','chain','mm','mm_add')]
        for case in cases:
            w.writerow(dict(zip(KEY,case), **simulate(cfg,*case,_cache=cache)))
    print(f'{len(cases)} cases in {time.perf_counter()-t:.3f} s')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='pr9579.json')
    p.add_argument('--output',default='prediction.csv')
    p.add_argument('--smoke',action='store_true',help='run one tiny case per operator')
    a = p.parse_args()
    if a.smoke and a.output=='prediction.csv':
        a.output='smoke.csv'
    run(json.loads(Path(a.config).read_text()),a.output,a.smoke)


if __name__ == '__main__':
    main()
