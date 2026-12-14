"""Paired old/new comparison on the separate device sweep."""
import csv
import json
from statistics import mean
from pathlib import Path
from time import perf_counter
from multisim import simulate, KEY
from report import read


def grid(arch, blind=False):
    cube = arch == 'AIC'
    if blind:
        for n in ((1,6,10,14,18,22,26) if cube else (1,6,10,14,18,24,32,40,48,54)):
            for hot in (1,0):
                yield n,48 if cube else 96,hot,'mm' if cube else 'add',1
        return
    for n in ((1,4,12,20,24,28) if cube else (1,4,12,20,36,44,52)):
        for t in ((32,64) if cube else (64,128)):
            for hot in (1,0):
                yield n,t,hot,'mm' if cube else 'add',1


def differences(arch,values):
    for key in values:
        n,t,h,op,r = key
        if h and n>1:
            yield ('NoC',n,t),values[key]-values[1,t,1,op,r]
        if not h:
            yield ('Storage',n,t),values[key]-values[n,t,1,op,r]
        yield ('Hot' if h else 'Scan',n,t),values[key]


def summarize(rows):
    for arch in ('AIC','AIV'):
        for metric in ('NoC','Storage','Hot','Scan'):
            selected = [row for row in rows if row[:2]==(arch,metric)]
            for scope in (['all','capacity'] if metric=='Storage' else ['all']):
                group = [r for r in selected if scope=='all' or r[4]>=128]
                y = [r[5] for r in group]
                scores = []
                for col in (6,7):
                    err = [abs(r[col]-r[5]) for r in group]
                    pct = [100*e/v for e,v in zip(err,y) if v>0]
                    scores.extend([mean(err),100*sum(err)/sum(map(abs,y)) if any(y) else None,mean(pct) if pct else None])
                yield arch,metric,scope,len(y),sum(v>0 for v in y),*scores


def write(path,fields,rows):
    with open(path,'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main(blind=False):
    start = perf_counter()
    cfgs = [json.loads(Path(d+'pr9579.json').read_text()) for d in ('v1/','')]
    rows,models = [],[]
    prefix = 'blind_' if blind else 'sweep_'
    for arch,file in [('AIC',prefix+'c_measured.csv'),('AIV',prefix+'v_measured.csv')]:
        measured = read(file,True,lambda:grid(arch,blind))
        variants = []
        for cfg in cfgs:
            cache = {}
            pred = {k:simulate(cfg,*k,_cache=cache)['us'] for k in grid(arch,blind)}
            variants.append(pred)
        models.extend((*k,v,variants[0][k],variants[1][k]) for k,v in measured.items())
        old,new = [dict(differences(arch,p)) for p in variants]
        for key,y in differences(arch,measured):
            metric,n,t = key
            mib = n*t*(128 if arch=='AIC' else 96)/1024
            rows.append((arch,metric,n,t,mib,y,old[key],new[key]))
    write(prefix+'predictions.csv',' '.join(KEY)+' measured_us old_us new_us',models)
    write(prefix+'deltas.csv','arch metric cores tiles scan_MiB measured_us old_us new_us',rows)
    write(prefix+'validation.csv','arch metric scope n positive old_MAE_us old_WAPE old_MAPE new_MAE_us new_WAPE new_MAPE',summarize(rows))
    print(f'Paired sweep in {perf_counter()-start:.2f} s')


if __name__=='__main__':
    import sys
    main("--blind" in sys.argv)
