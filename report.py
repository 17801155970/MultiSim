import csv
import math
from statistics import median, mean
from pathlib import Path
from multisim import suite


def read(path, measured=False):
    rows = {k:{} for k in suite()}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            k = (int(r['cores']), int(r['tiles']), int(r['hot']), r['op'], int(r['rounds']))
            i = int(r['sample']) if measured else 0
            v = float(r['us'])
            if not math.isfinite(v) or v<=0 or i in rows[k]:
                raise ValueError(r)
            rows[k][i] = v
    if any(set(d)!=set(range(11 if measured else 1)) for d in rows.values()):
        raise ValueError('incomplete sample set')
    return {k:median(d.values()) for k,d in rows.items()}


def metrics(d):
    for k in suite():
        n,t,h,op,r = k
        if r>1:
            if n==1:
                yield '核 · Add 增量含屏障',f'{r} 轮差分 / 单次', (d[k]-d[n,t,h,op,1])/((r-1)*t)
        else:
            desc = f'{op} × {n} AIV · '+('地址复用' if h else '顺序扫描')
            if h and n>1 and op=='add':
                yield 'NoC 代理 · 热地址并发增量', desc, d[k]-d[1,t,h,op,1]
            if not h and n>=28 and op=='add':
                yield '存储代理 · 扫描与复用差值',desc,d[k]-d[n,t,1,op,1]
            yield '端到端 · 双核函数串行' if op=='chain' else 'SoC · 单算子',desc,d[k]


def compare(pred, real=None):
    m = {(a,b):v for a,b,v in metrics(real)} if real else {}
    for a,b,p in metrics(pred):
        y = m.get((a,b))
        err = 100*(p-y)/y if y and y>0 else None
        yield a,b,p,y,err


if __name__ == '__main__':
    path = Path('measured.csv')
    rows = list(compare(read('prediction.csv'), read(path,True) if path.exists() else None))
    with open('errors.csv','w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['指标','负载','仿真 us','实测 us','有符号误差 %'])
        w.writerows(rows)
    def fmt(x):
        return '—' if x is None else f'{x:,.5f}'
    status = '实测中位数 · 11 次采样' if path.exists() else '仅仿真 · 等待空闲卡实测'
    html = '''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MultiSim | 9579</title>
<style>
body{max-width:1040px;margin:auto;padding:4%;font:16px/1.75 system-ui;color:#162f43;background:#f6f8fb}
h1{font-size:clamp(26px,5vw,46px);margin:10px 0}small,h2{color:#08685f}section{background:white;padding:3%;border-radius:18px;margin:24px 0;overflow:auto}
table{width:100%;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}
td,th{padding:8px;border-bottom:1px solid #dfe7ef}td:first-child,th:first-child{text-align:left}
strong{color:#a4511e}img{width:100%;min-width:650px}summary{cursor:pointer}</style>
<small>MULTISIM　 /　 ASCEND 950PR　 /　 9579</small>
<h1>从向量核到双算子执行时间</h1><strong>'''+status+'''</strong>
<section><img src="architecture.svg" alt="核、片上网络和共享存储的请求与回传路径">
<p>每个向量核处理 128 个 32 KiB 分块。每块读取两份 FP32 数据，计算后写回一份。chain 依次执行 Add 和 Mul，中间结果经过全局地址空间。端到端计时覆盖设备流内两个核函数，不含主机数据传输。</p></section>
<p>下表时间单位均为 µs。误差为（预测 − 实测）/ 实测。实测差值非正时保留原值并排除出 MAPE。并发差分包含 L2、DMA、同步与调度影响，不能单独验证物理 NoC。网格布局、端口和链路带宽是假设。</p>'''
    for layer in dict.fromkeys(row[0] for row in rows):
        group = [r for r in rows if r[0]==layer]
        errors = [abs(r[-1]) for r in group if r[-1] is not None]
        score = f'{mean(errors):.2f}%' if errors else '—'
        html += f'<section><h2>{layer}</h2>MAPE　{score}　有效 {len(errors)} / {len(group)}<table><tr><th>用例</th><th>仿真</th><th>实测</th><th>误差 %</th></tr>'
        for _,name,p,y,e in group:
            html += f'<tr><td>{name}</td><td>{fmt(p)}</td><td>{fmt(y)}</td><td>{fmt(e)}</td></tr>'
        html += '</table></section>'
    Path('report.html').write_text(html+'</html>',encoding='utf8')
