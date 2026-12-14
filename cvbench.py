"""Paired isolated, serial and concurrent execution on the same hardware grid."""
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from extended import Stream, schedule, service
from multisim import miss_weight
from report import read


def grid(test=False):
    for t in ((18,28,36,48) if test else (20,24,32,40)):
        for n in ((5,10,14,18,22,26) if test else (6,12,16,20,24,28)):
            yield n,t


def cases(test=False):
    for n,t in grid(test):
        for op in ('contiguous','bmm128','serial','parallel'):
            yield 2*n if op=='contiguous' else n,t,0,op,1


def endpoints(c,n,t):
    result = dict(groups=n,tiles=t,mib=n*t*320/1024)
    for miss,suffix in enumerate(('hit','miss')):
        def jobs():
            return [Stream(c,miss,n,t,'bmm128'),Stream(c,miss,2*n,t,'contiguous')]
        a,v = jobs()
        result['cube_'+suffix] = schedule([a])/1000
        result['vec_'+suffix] = schedule([v])/1000
        streams = jobs()
        result['parallel_'+suffix] = (schedule(streams)+c['stream_event_ns'])/1000
        result['serial_'+suffix] = result['cube_'+suffix]+result['vec_'+suffix]
    return result


def save(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def generate(test=False):
    c=json.loads(Path('pr9579.json').read_text())
    start=perf_counter()
    rows=[endpoints(c,n,t) for n,t in grid(test)]
    save(('cv_test' if test else 'cv_dev')+'_paths.csv',rows)
    print('elapsed',perf_counter()-start)


def load_paths(prefix):
    with open(prefix+'_paths.csv',newline='') as f:
        return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]


def interpolate(row,op,w,extra=0):
    return (row[op+'_hit']+extra/1000)*(1-w)+row[op+'_miss']*w


def fit(rows,measured,c):
    # Only cv_dev measurements are passed by the CLI. No per-shape coefficients.
    for op in ('serial','parallel','contiguous'):
        vector = op=='contiguous'
        def score(center,power,delay):
            errors = []
            for row in rows:
                n,t = int(row['groups']),int(row['tiles'])
                w = 1/(1+(c['l2_mib']*center/(row['mib']*(0.6 if vector else 1)))**power)
                y = measured[n*2 if vector else n,t,0,op,1]
                errors.append(abs(interpolate(row,"vec" if vector else op,w,delay)/y-1))
            return mean(errors),center,power,delay
        _,center,power,delay = min(score(b/100,e,d) for b in range(100,151,2)
                                    for e in range(4,9) for d in range(0,8001,2000))
        yield op,dict(center=center,power=power,resident_ns=delay)


def compare(rows,measured,c):
    for row in rows:
        n,t = int(row['groups']),int(row['tiles'])
        footprint = row['mib']*2**20
        base = miss_weight(c,footprint,True)
        record = dict(aic=n,aiv=n*2,tiles=t,mib=row['mib'])
        for op,key,part in [('cube','bmm128',0.4),('vec','contiguous',0.6),
                            ('serial','serial',1),('parallel','parallel',1)]:
            y = measured[2*n if op=='vec' else n,t,0,key,1]
            w,extra = service(c,key,footprint*part,op!='vec')
            old = interpolate(row,op,base if part==1 else miss_weight(c,footprint*part,op=="cube"))
            new = interpolate(row,op,w,extra)
            record.update({op+'_real':y,op+'_old':old,op+'_new':new})
        for variant in ('real','old','new'):
            record['speedup_'+variant] = record['serial_'+variant]/record['parallel_'+variant]
        yield record


def summary(records):
    for op in ('cube','vec','serial','parallel','speedup'):
        values = [r[op+'_real'] for r in records]
        line = dict(metric=op,count=len(records))
        for variant in ('old','new'):
            ae = [abs(r[op+'_'+variant]-y) for r,y in zip(records,values)]
            ape = [100*e/y for e,y in zip(ae,values)]
            line[variant+'_MAE'] = mean(ae)
            line[variant+'_MAPE'] = mean(ape)
            line[variant+'_max_APE'] = max(ape)
        yield line


def evaluate(test=False):
    prefix = 'cv_test' if test else 'cv_dev'
    rows = load_paths(prefix)
    c = json.loads(Path('pr9579.json').read_text())
    if [(r['groups'],r['tiles']) for r in rows]!=list(grid(test)):
        raise ValueError('incomplete or misordered endpoint grid')
    measured = read(prefix+'_measured.csv',True,lambda:cases(test))
    if not test:
        print('Grid search on development only:',dict(fit(rows,measured,c)))
    records = list(compare(rows,measured,c))
    save(prefix+'_results.csv',records)
    save(prefix+'_summary.csv',list(summary(records)))


if __name__=='__main__':
    import sys
    test = '--test' in sys.argv
    if '--reuse' not in sys.argv:
        generate(test)
    evaluate(test)
