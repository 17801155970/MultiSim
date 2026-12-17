"""Shape-aware microbenchmarks and a shared queue for two execution streams."""
import csv
import heapq
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from multisim import Fabric, TILE, miss_weight
from report import read

VEC = ('exp','sum_broadcast','softmax','rmsnorm','layernorm','swiglu',
       'lane_major','shared_read','permuted','mixed','contiguous')
CUBE_BASE = {'bmm64':(64,64,64),'bmm128x64x128':(128,64,128),
             'padded61x59x63':(64,64,64),'bmm128':(128,128,128)}
NEW_UNARY = ('abs','relu','neg','log','sqrt','reciprocal',
             'sigmoid','tanh','silu','copy')
NEW_BINARY = ('sub','div','max','min')
NEW_CUBE = {'bmm128x128x64':(128,128,64),
            'bmm64x128x128':(64,128,128),
            'bmm128x256x64':(128,256,64)}
CUBE = {**CUBE_BASE, **NEW_CUBE}
OPS = (*VEC,*CUBE_BASE,'serial','parallel')
NEW_OPS = (*NEW_UNARY, *NEW_BINARY, *NEW_CUBE)
ALL_OPS = (*OPS, *NEW_OPS)
UNARY = set(VEC[:5]) | set(NEW_UNARY)


def cases(check=False):
    for n in ((4,16,24) if check else (1,8,28)):
        for op in OPS:
            yield n,24 if check else 32,0,op,1


def address(op,n,t,lane,tiles):
    i = t*n+lane
    if op=='lane_major':
        return lane*tiles+t
    if op=='shared_read':
        return t
    if op=='permuted':
        return (101*i+7)%(n*tiles)
    if op=='mixed' and t%2==0:
        return lane
    return i


class Stream(Fabric):
    def __init__(self,c,miss,n,tiles,op,hot=0):
        super().__init__(c,miss)
        self.op,self.n,self.tiles = op,n,tiles
        self.cube = op in CUBE
        self.done = [0.0]*n
        self.dma = c['cube_dma_ns'] if self.cube else c['dma_ns']
        if self.cube:
            m,k,p = CUBE[op]
            self.read,self.write = (m+p)*k*2,m*p*4
            if (self.read>c['l1_kib']*1024 or self.write>c['l0c_kib']*1024 or
                m*k*2>c['l0a_kib']*1024 or k*p*2>c['l0b_kib']*1024):
                raise ValueError('cube capacity')
            self.group_bw = self.lane_bw = (c['cube_read_GBs'],
                c['cube_miss_write_GBs' if miss else 'cube_write_GBs'])
            cycles = (c['mmad_start_cycles'] + m*k*p/4096*c['mmad_cycles_per_fractal']
                      + c.get('mmad_issue_cycles',0))
            self.math = cycles*1000/c['mhz'] + self.read/c['l1_to_l0_GBs'] + 2*c['barrier_ns']
            self.footprint = (n if hot else n*tiles)*(self.read+self.write)
        else:
            if 4*TILE+256>c['ub_kib']*1024:
                raise ValueError('vector capacity')
            self.read,self.write = (TILE if op in UNARY else 2*TILE),TILE
            self.group_bw = c['group_read_GBs'],c['group_write_GBs']
            self.lane_bw = c['lane_read_GBs'],c['lane_write_GBs']
            cost = c.get('vector_cost',{}).get(op,1)
            self.math = cost*(TILE/c['vector_bytes']*c['cycles_per_repeat']*1000/c['mhz']+c['barrier_ns'])
            if hot:
                self.footprint = n*(self.read+self.write)
            else:
                unique = len({address(op,n,t,l,tiles) for t in range(tiles) for l in range(n)})
                self.footprint = unique*TILE + n*tiles*self.read
        if any(x%c['burst'] for x in (self.read,self.write)):
            raise ValueError('unaligned burst')
        self.chunks = (self.read//c['burst'],self.write//c['burst'])

    def stripe(self,lane,phase,i):
        t = phase//2
        if not self.cube and phase%2==0 and i<TILE//self.c['burst']:
            src = address(self.op,self.n,t,lane,self.tiles)
            return src%self.n+src//self.n+i
        return lane+t+i

    def finish(self):
        c,n = self.c,self.n
        fan = -math.expm1(-(n-1)/c['fanout_scale'])
        if self.cube:
            tail = fan*c['cube_fanout_ns']
            exposed = c['cube_exposed_ns']
        else:
            tail = (fan*c['vector_fanout_ns']+c['vector_lane_ns']*(n-1)
                    +c['vector_launch_tail_ns']*(-math.expm1(-(n-1)/2))/self.tiles)
            pressure = n*(self.read+self.write)/(c['hbm_GBs']*1000)
            exposed = c['vector_exposed_ns']/(1+(pressure/2.5)**3)
        end = max(self.done)+c['barrier_ns']+self.tiles*(tail+self.miss*exposed)
        if self.cube:
            end = max(end,self.start+c['launch_ns']+self.tiles*c.get('cube_issue_floor_ns',0))
        return end


def schedule(streams,start=0):
    # Stream-local dependencies with one shared resource calendar.
    events,free = [],defaultdict(float)
    ticket = 0
    for s in streams:
        s.start = start
        s.free = free
        for lane in range(s.n):
            ticket += 1
            heapq.heappush(events,(start+s.c['launch_ns']+s.dma,ticket,s,lane,0,0))
    while events:
        now,_,s,lane,phase,i = heapq.heappop(events)
        write = phase%2
        end,flight = s.transfer(now,lane,write,s.stripe(lane,phase,i))
        s.done[lane] = max(s.done[lane],end+flight)
        if i+1<s.chunks[write]:
            at,i = end,i+1
        elif phase+1<2*s.tiles:
            at = s.done[lane]+s.c['barrier_ns']+s.dma+(0 if write else s.math)
            phase,i = phase+1,0
        else:
            continue
        ticket += 1
        heapq.heappush(events,(at,ticket,s,lane,phase,i))
    return max(s.finish() for s in streams)


def service(c,op,footprint,cube):
    """Effective service mixture, not an estimate of physical cache capacity."""
    fit = c.get('cv_service',{}).get(op)
    if fit is None:
        return miss_weight(c,footprint,cube),0
    ratio = c['l2_mib']*2**20*fit['center']/footprint
    return 1/(1+ratio**fit['power']),fit['resident_ns']


def predict(c,n,tiles,op,hot=0):
    limit = c['groups']*(c['lanes'] if op not in CUBE else 1)
    if op not in ALL_OPS or not 1<=n<=limit or tiles<1:
        raise ValueError('invalid workload')
    pair = op in ('serial','parallel')
    jobs = [(n,'bmm128'),(2*n,'contiguous')] if pair else [(n,op)]
    if any(count>c['groups']*c['lanes'] for count,_ in jobs):
        raise ValueError('vector count')
    total = defaultdict(float)
    for miss in (False,True):
        streams = [Stream(c,miss,count,tiles,name,hot=hot) for count,name in jobs]
        w,resident = service(c,op,sum(s.footprint for s in streams),streams[0].cube)
        prob = w if miss else 1-w
        if not prob:
            continue
        if op=='serial':
            end = schedule(streams[1:],schedule(streams[:1]))
        else:
            end = schedule(streams)
        if op=='parallel':
            end += c.get('stream_event_ns',0)
        total['us'] += (end + (0 if miss else resident))*prob/1000
        for s in streams:
            for key,v in s.stats.items():
                total[key] += prob*v
    return dict(total)


def main(check=False):
    start = time.perf_counter()
    c = json.loads(Path('pr9579.json').read_text())
    prefix = 'check_grid' if check else 'extended'
    real = read(prefix+'_measured.csv',True,lambda:cases(check))
    summaries = defaultdict(list)
    with open(prefix+'_results.csv','w',newline='') as out:
        w = csv.writer(out)
        w.writerow(['op','cores','tiles','measured_us','predicted_us','error_pct','bytes','hbm_bytes','byte_hops','link_wait_ns'])
        for key,y in real.items():
            n,t,_,op,_ = key
            r = predict(c,n,t,op)
            err = (r['us']/y-1)*100
            w.writerow([op,n,t,y,r['us'],err,round(r['bytes']),r.get('hbm_bytes',0),
                        round(r['byte_hops']),r.get('link_wait_ns',0)])
            summaries[op].append(abs(err))
    print('MAPE', {op:round(mean(v),2) for op,v in summaries.items()})
    print('elapsed',round(time.perf_counter()-start,2))


if __name__=='__main__':
    import sys
    main('--check' in sys.argv)
