import csv
import math
from statistics import median, mean
from pathlib import Path
from multisim import suite, cube_suite


def read(path, measured=False, cases=suite):
    rows = {k:{} for k in cases()}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            k = (int(r['cores']), int(r['tiles']), int(r['hot']), r['op'], int(r['rounds']))
            i = int(r['sample']) if measured else 0
            v = float(r['us'])
            if k not in rows or not math.isfinite(v) or v<=0 or i in rows[k]:
                raise ValueError(r)
            rows[k][i] = v
    if any(set(d)!=set(range(11 if measured else 1)) for d in rows.values()):
        raise ValueError('incomplete sample set')
    return {k:median(d.values()) for k,d in rows.items()}


def metrics(d):
    for k in suite():
        if k not in d:
            continue
        n,t,h,op,r = k
        if r>1:
            if n==1:
                yield 'AIV 核 · Add 增量含屏障',f'{r} 轮差分 / 单次', (d[k]-d[n,t,h,op,1])/((r-1)*t)
        else:
            desc = f'{op} × {n} AIV · '+('地址复用' if h else '顺序扫描')
            if h and n>1 and op=='add':
                yield 'AIV NoC 代理 · 热地址并发增量', desc, d[k]-d[1,t,h,op,1]
            if not h and n>=28 and op=='add':
                yield 'AIV 存储代理 · 扫描与复用差值',desc,d[k]-d[n,t,1,op,1]
            yield '端到端 · AIV Add → Mul' if op=='chain' else 'SoC · AIV 单算子',desc,d[k]


    for k in cube_suite():
        if k not in d:
            continue
        n,t,h,op,r = k
        if r>1:
            yield 'AIC 核 · MMAD 含屏障','17 轮差分 / 单次',(d[k]-d[n,t,h,op,1])/((r-1)*t)
            continue
        desc = f'{op} × {n} AIC · '+('地址复用' if h else '顺序扫描')
        if op=='mm' and h and n>1:
            yield 'AIC NoC 代理 · 热地址并发增量', desc, d[k]-d[1,t,h,op,1]
        if op=='mm' and not h and n>=16:
            yield 'AIC 存储代理 · 扫描与复用差值',desc,d[k]-d[n,t,1,op,1]
        yield '端到端 · AIC MatMul → AIV Add' if op=='mm_add' else 'SoC · AIC MatMul',desc,d[k]


def compare(pred, real=None):
    m = {(a,b):v for a,b,v in metrics(real)} if real else {}
    for a,b,p in metrics(pred):
        y = m.get((a,b))
        err = 100*(p-y)/y if y and y>0 else None
        yield a,b,p,y,err


if __name__ == '__main__':
    path = Path('measured.csv')
    cube_path = Path('cube_measured.csv')
    pred = read('prediction.csv',cases=lambda: (*suite(),*cube_suite()))
    real = read(path,True) if path.exists() else {}
    if cube_path.exists():
        real.update(read(cube_path,True,cube_suite))
    rows = list(compare(pred,real))
    with open('errors.csv','w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['指标','负载','仿真 us','实测 us','有符号误差 %'])
        w.writerows(rows)
    def fmt(x):
        return '—' if x is None else f'{x:,.5f}'
    status = '实测中位数 · 11 次采样' if real else '仅仿真 · 等待空闲卡实测'
    html = '''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MultiSim | 9579</title>
<style>
body{max-width:1040px;margin:auto;padding:4%;font:16px/1.75 system-ui;color:#162f43;background:#f6f8fb}
h1{font-size:clamp(26px,5vw,46px);margin:10px 0}small,h2{color:#08685f}section{background:white;padding:3%;border-radius:18px;margin:24px 0;overflow:auto}
table{width:100%;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}
td,th{padding:8px;border-bottom:1px solid #dfe7ef}td:first-child,th:first-child{text-align:left}
strong{color:#a4511e}img{width:100%;min-width:650px}summary{cursor:pointer}</style>
<small>MULTISIM　 /　 ASCEND 950PR　 /　 9579</small>
<h1>AIC 与 AIV 的分层时延验证</h1><strong>'''+status+'''</strong>
<section><img src="architecture.svg" alt="核、片上网络和共享存储的请求与回传路径">
<p>AIC 按 128³ 执行 64 块 FP16 矩阵乘，FP32 累加，mm_add 由同等数量的 AIV 对结果执行 C+C。纯向量测试中，每个向量核处理 128 个 32 KiB 分块。每块读取两份 FP32 数据，计算后写回一份。chain 依次执行 Add 和 Mul，中间结果经过全局地址空间。端到端计时覆盖设备流内两个核函数，不含主机数据传输。</p></section>
<p>950PR 9579 · 2 卡 · 2026-12-14。原用例与开发集用于校准，独立验证采用 AIC 48 块和 AIV 96 块，误差为样本内结果。AIC 与 AIV 通过 GM 串行交接。下方逐项表为原 49 组，独立逐项数据见 blind_deltas.csv。</p><p>下表时间单位均为 µs。误差为（预测 − 实测）/ 实测。实测差值非正时保留原值并排除出 MAPE。并发差分包含 L2、DMA、同步与调度影响，不能单独验证物理 NoC。网格布局、端口和链路带宽是假设。</p>'''
    validation = ''
    for prefix,title in [('blind','独立验证 · 34 组新负载'),('sweep','开发集 · 52 组扩展负载')]:
        src = Path(prefix+'_validation.csv')
        if not src.exists():
            continue
        validation += f'<section><h2>{title}</h2><table><tr><th>指标</th><th>样本对</th><th>旧 MAE</th><th>新 MAE</th><th>旧 WAPE</th><th>新 WAPE</th><th>旧 MAPE</th><th>新 MAPE</th></tr>'
        names = dict(NoC='热地址并发差',Storage='扫描 − 复用',Hot='复用总时延',Scan='扫描总时延')
        with src.open(newline='') as f:
            for r in csv.DictReader(f):
                label = r['arch']+' '+names[r['metric']]
                if r['scope']=='capacity':
                    label += ' ≥128 MiB'
                validation += f'<tr><td>{label}</td><td>{r["positive"]} / {r["n"]}</td>'
                for col in ('MAE_us','WAPE','MAPE'):
                    for variant in ('old','new'):
                        v = r[variant+'_'+col]
                        suffix = ' µs' if col=='MAE_us' else '%'
                        validation += f'<td>{float(v):.2f}{suffix}</td>' if v else '<td>—</td>'
                validation += '</tr>'
        validation += '</table><p>样本对为正差值数 / 全部对数。MAE 为绝对误差均值，WAPE 为绝对误差之和除以实测绝对值之和，两者保留全部差值。MAPE 仅统计实测为正的项。容量行是子集。</p></section>'
    if Path('blind_validation.csv').exists():
        validation = '<section><h2>仍需关注的误差</h2><p>22 和 26 AIC 扫描工作集分别为 132、156 MiB。扫描减复用的实测差为 21.87、37.54 µs，仿真为 30.80、47.09 µs。26 核这一项比旧版差。开发集 52 AIV × 128 块复用的两次中位数为 242.24 和 144.24 µs，保留首轮数据。</p></section>' + validation
    extras = ''
    grids = ('extended_results.csv','check_grid_results.csv')
    if all(Path(name).exists() for name in grids):
        from extended import OPS
        stats = []
        for file in grids:
            with open(file,newline='') as f:
                samples = list(csv.DictReader(f))
            stats.append({op:mean(abs(float(r['error_pct'])) for r in samples if r['op']==op) for op in OPS})
        extras = '<section><h2>17 种设备场景 · 历史回归</h2>'
        extras += '<p>两套历史负载用当前参数复算。部分核数与新开发集重复。并发为双流独立任务，计时包含事件等待。表内数值为三个核数的 MAPE。</p>'
        extras += '<table><tr><th>负载</th><th>开发集 · 32 块</th><th>回归集 · 24 块</th><th>回归误差分布</th></tr>'
        for op in OPS:
            a,b = [v[op] for v in stats]
            color = '#ae531b' if b>=10 else '#16796e'
            extras += f'<tr><td>{op}</td><td>{a:.2f}%</td><td>{b:.2f}%</td><td><div style="height:9px;background:{color};width:{100*b/max(stats[1].values()):.1f}%"></div></td></tr>'
        extras += f'<tr><th>全部</th><th>{mean(stats[0].values()):.2f}%</th><th>{mean(stats[1].values()):.2f}%</th><th></th></tr></table></section>'
    cv = ''
    if Path('cv_test_results.csv').exists():
        with open('cv_test_results.csv', newline='') as f:
            pairs = list(csv.DictReader(f))
        from cvbench import summary
        numeric = [{k:float(v) for k,v in r.items()} for r in pairs]
        scores = list(summary(numeric))
        labels = ['AIC 矩阵乘','AIV 连续 Add','同流串行','双流并发','串行 / 并发加速比']
        cv = '<section><h2>双流专项 · 独立验证</h2><p>四种执行方式 × 24 组核数和分块数组合。AIV 核数为 AIC 的两倍。两条流处理独立任务，计时含启动和汇合事件。</p>'
        cv += '<table><tr><th>指标</th><th>旧 MAPE</th><th>新 MAPE</th><th>新最大误差</th></tr>'
        for label,r in zip(labels,scores):
            cv += f'<tr><td>{label}</td><td>{r["old_MAPE"]:.2f}%</td><td>{r["new_MAPE"]:.2f}%</td><td>{r["new_max_APE"]:.2f}%</td></tr>'
        cv += '</table><details><summary>逐组双流耗时 · µs</summary><table><tr><th>AIC / AIV × 块</th><th>工作集 MiB</th><th>实测</th><th>旧预测</th><th>新预测</th><th>有符号误差</th></tr>'
        for r in sorted(numeric,key=lambda x:x['mib']):
            y,a,b = [r['parallel_'+k] for k in ('real','old','new')]
            cv += f'<tr><td>{r["aic"]:g} / {r["aiv"]:g} × {r["tiles"]:g}</td><td>{r["mib"]:g}</td><td>{y:.2f}</td><td>{a:.2f}</td><td>{b:.2f}</td><td>{100*(b/y-1):+.2f}%</td></tr>'
        cv += '</table></details></section>'
    validation = cv+extras+validation
    overview = '<section><h2>原 49 组校准集 · 平均绝对百分比误差</h2><table><tr><th>路径</th><th>核差分</th><th>NoC 代理</th><th>存储差分</th><th>SoC</th><th>端到端</th></tr>'
    for arch in ('AIC','AIV'):
        overview += f'<tr><td>{arch}</td>'
        for key in ('核 ·','NoC','存储','SoC','端到端'):
            values = [abs(e) for a,_,_,_,e in rows if (('AIC' in a)==(arch=='AIC')) and key in a and e is not None]
            overview += f'<td>{mean(values):.2f}%</td>' if values else '<td>—</td>'
        overview += '</tr>'
    html = html.replace('<section><img',validation+overview+'</table></section><section><img')
    for layer in sorted(set(row[0] for row in rows),key=lambda v:('AIC' not in v,v)):
        group = [r for r in rows if r[0]==layer]
        errors = [abs(r[-1]) for r in group if r[-1] is not None]
        score = f'{mean(errors):.2f}%' if errors else '—'
        html += f'<section><h2>{layer}</h2>MAPE　{score}　有效 {len(errors)} / {len(group)}<table><tr><th>用例</th><th>仿真</th><th>实测</th><th>误差 %</th></tr>'
        for _,name,p,y,e in group:
            html += f'<tr><td>{name}</td><td>{fmt(p)}</td><td>{fmt(y)}</td><td>{fmt(e)}</td></tr>'
        html += '</table></section>'
    Path('report.html').write_text(html+'</html>',encoding='utf8')
