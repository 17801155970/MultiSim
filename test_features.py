import csv
import io
import json
import os
import runpy
import tempfile
import unittest
from contextlib import redirect_stdout, chdir
from pathlib import Path
from unittest.mock import patch
import sys
import multisim as ms
import validate
import extended as ex
import report
from test_multisim import C

ROOT = Path(__file__).resolve().parent


class Features(unittest.TestCase):
    def test_fabric(self):
        for a in range(28):
            for b in range(28):
                edges = ms.route(a,b,7)
                self.assertEqual(len(edges),abs(a%7-b%7)+abs(a//7-b//7))
                pos = a
                for u,v in edges:
                    self.assertEqual(pos,u)
                    self.assertTrue(abs(u-v)==7 or abs(u-v)==1 and u//7==v//7)
                    pos = v
                self.assertEqual(pos,b)
        for res in ('link','group','mem','port'):
            f = ms.Fabric(C,True)
            f.cube=False
            f.lane_bw=f.group_bw=(100,100)
            key={'link':(0,1),'group':('group',1,0),'mem':('mem',0),'port':('port',0)}[res]
            f.free[key]=80
            f.transfer(0,2,0,0)
            self.assertEqual(f.stats[res+'_wait_ns'],80)

    def test_limits(self):
        for change in [dict(ports=[]),dict(ports=[28]),dict(burst=0),dict(burst=37),
                       dict(columns=0),dict(hbm_GBs=0),dict(l2_mib=-1)]:
            with self.assertRaises(ValueError):
                ms.simulate(dict(C,**change),1,1,0,'add',1)
        with self.assertRaises(ValueError):
            ms.simulate(dict(C,ub_kib=96),1,1,1,'mm_add',1)
        for arg in [(0,'mm',1),(1,'other',1),(1,'mul',2)]:
            with self.assertRaises(ValueError):
                ms.simulate(C,1,arg[0],0,arg[1],arg[2])

    def test_pair(self):
        for op in ex.OPS:
            r = ex.predict(C,2,3,op)
            self.assertGreater(r['us'],0)
            self.assertGreater(r['bytes'],0)
        serial = ex.predict(C,4,4,'serial')
        parallel = ex.predict(C,4,4,'parallel')
        self.assertAlmostEqual(serial['bytes'],parallel['bytes'])
        self.assertLess(parallel['us'],serial['us'])
        self.assertGreater(ex.predict(dict(C,port_GBs=5),4,4,'parallel')['us'],parallel['us'])
        self.assertEqual(len(list(ex.cases())),51)

    def test_address(self):
        for op in ('lane_major','contiguous','permuted','shared_read','mixed'):
            s = {ex.address(op,8,t,l,32) for t in range(32) for l in range(8)}
            self.assertEqual(len(s),{'mixed':136,'shared_read':32}.get(op,256))
        self.assertEqual(ex.address('shared_read',8,1,3,32),1)
        for op in ['bad','serial']:
            with self.assertRaises(ValueError):
                ex.predict(dict(C,lanes=1),28,1,op)
        for cfg,op in [(dict(ub_kib=8),'exp'),(dict(l1_kib=1),'bmm64'),(dict(burst=7),'exp')]:
            with self.assertRaises(ValueError):
                ex.predict(dict(C,**cfg),1,1,op)
        self.assertGreater(ex.predict(dict(C,l2_mib=0),1,1,'bmm64')['hbm_bytes'],0)

    def test_cache(self):
        cache = {}
        for op in ('add','mul','chain','mm','mm_add'):
            for hot in (0,1):
                args = C,2,3,hot,op,1
                self.assertEqual(ms.simulate(*args),ms.simulate(*args,_cache=cache))
        self.assertEqual(len(cache),8)
        self.assertEqual(len(set(ms.suite())|set(ms.cube_suite())),49)

    def test_parser(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'test.csv'
            header='cores,tiles,hot,op,rounds,sample,us\n'
            for rows in [[],['1,128,1,add,1,0,0'],['1,128,1,add,1,0,nan'],
                         ['1,128,1,add,1,0,1']*2,['1,128,1,bad,1,0,1']]:
                p.write_text(header+'\n'.join(rows))
                with self.assertRaises(ValueError):
                    report.read(p,True)
        for arch,prefix in [('AIC','c'),('AIV','v')]:
            for blind in (True,False):
                path=('blind_' if blind else 'sweep_')+prefix+'_measured.csv'
                values=report.read(path,True,lambda: validate.grid(arch,blind))
                self.assertGreater(len(values),0)
        data={k:1 for k in ms.cube_suite()}
        self.assertTrue(any(r[-1] is None for r in report.compare(data,data)))

    def test_collect(self):
        text = '| 2 | Ascend950PR | OK | 170 |\n| | | 0000:8B:00.0 | 0 0 / 0 |\nNo running processes found in NPU 2'
        for checks,ok in [([''],False),([text,''],False),([text,text,'wrong'],False),
                          ([text,text,'NPU Name : 9579',''],False),
                          ([text,text,'NPU Name : 9579',text],True)]:
            with tempfile.TemporaryDirectory() as tmp,chdir(tmp),patch.object(sys,'argv',['collect.py','extended']),patch('time.sleep'),patch('subprocess.check_output',side_effect=checks),patch('subprocess.run') as launch,redirect_stdout(io.StringIO()):
                if ok:
                    runpy.run_path(str(ROOT/'collect.py'),run_name='__main__')
                    self.assertEqual(launch.call_args.args[0],['./extended','2'])
                else:
                    with self.assertRaises(SystemExit):
                        runpy.run_path(str(ROOT/'collect.py'),run_name='__main__')
                    launch.assert_not_called()

    def test_reports(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp,chdir(tmp):
            shutil.copy(ROOT/'prediction.csv','.')
            runpy.run_path(str(ROOT/'report.py'),run_name='__main__')
            self.assertIn('仅仿真',Path('report.html').read_text(encoding='utf8'))
            for name in ('cube_measured','measured','blind_validation','sweep_validation','extended_results','check_grid_results','cv_test_results'):
                shutil.copy(ROOT/(name+'.csv'),'.')
            runpy.run_path(str(ROOT/'report.py'),run_name='__main__')
            self.assertIn('独立验证',Path('report.html').read_text(encoding='utf8'))
            self.assertEqual(len(Path('errors.csv').read_text(encoding='utf-8-sig').splitlines()),54)

    def test_command_lines(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp,chdir(tmp),redirect_stdout(io.StringIO()):
            Path('v1').mkdir()
            for name in ['pr9579.json','v1/pr9579.json','extended_measured.csv',
                         'sweep_c_measured.csv','sweep_v_measured.csv','blind_c_measured.csv','blind_v_measured.csv']:
                shutil.copy(ROOT/name,name)
            # Exercise CLI plumbing with cheap deterministic fixture latencies.
            with patch('multisim.simulate',side_effect=lambda cfg,n,t,h,op,r,**kw:{'us':n+t+r-h}):
                for flag in ['--blind','--development']:
                    with patch.object(sys,'argv',['validate.py',flag]):
                        runpy.run_path(str(ROOT/'validate.py'),run_name='__main__')
                for prefix in ('sweep','blind'):
                    self.assertTrue(Path(prefix+'_validation.csv').exists())
            with patch('multisim.Fabric.kernel',return_value=500),patch.object(sys,'argv',['multisim.py','--output','fixture.csv']):
                ms.main()
                self.assertEqual(len(Path('fixture.csv').read_text().splitlines()),50)
            with patch.object(sys,'argv',['multisim.py','--smoke']):
                runpy.run_path(str(ROOT/'multisim.py'),run_name='__main__')
                self.assertEqual(len(Path('smoke.csv').read_text().splitlines()),6)
                with patch('report.read',return_value={(1,1,0,'exp',1):1}):
                    runpy.run_path(str(ROOT/'extended.py'),run_name='__main__')
                self.assertIn('exp',Path('extended_results.csv').read_text())

    def test_zero_deltas(self):
        rows=[(arch,metric,2,32,128,0,0,0) for arch in ('AIV','AIC')
              for metric in ('Storage','NoC','Hot','Scan')]
        self.assertTrue(all(row[-1] is None and row[-2] is None for row in validate.summarize(rows)))

    def test_hardware_grids(self):
        for check in (True,False):
            name = 'check_grid' if check else 'extended'
            samples = report.read(name+'_measured.csv',True,lambda:ex.cases(check))
            with open(name+'_results.csv') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),51)
            for row in rows:
                key = (int(row['cores']),int(row['tiles']),0,row['op'],1)
                self.assertEqual(samples[key],float(row['measured_us']))
                self.assertAlmostEqual(float(row['error_pct']),100*(float(row['predicted_us'])/samples[key]-1))

    def test_graph_references(self):
        import graphs
        self.assertTrue(callable(graphs.evaluate))
        with tempfile.TemporaryDirectory() as tmp,chdir(tmp):
            Path('pr9579.json').write_text(json.dumps(C))
            runpy.run_path(str(ROOT/'graphs.py'),run_name='__main__')
            with open('graph_checks.csv') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),5)
            for row in rows:
                self.assertLess(float(row['cpu_max_abs_diff']),1e-10)
                self.assertGreater(float(row['stage_estimate_us']),0)

    def test_many_to_one(self):
        # All groups target one logical endpoint. Returning reads exercise
        # fan-out, while writes exercise many-to-one traffic.
        one = dict(C,ports=[0],port_GBs=90)
        many = dict(C,port_GBs=90)
        for op in ('shared_read','mixed','bmm128','parallel'):
            a = ex.predict(one,8,2,op)
            b = ex.predict(many,8,2,op)
            self.assertGreater(a['port_wait_ns'],b['port_wait_ns'])
            self.assertGreater(a['us'],b['us'])
            self.assertAlmostEqual(a['bytes'],b['bytes'])

    def test_cv_calibration(self):
        import cvbench as cv
        dev = report.read('cv_dev_measured.csv',True,cv.cases)
        self.assertEqual(dict(cv.fit(cv.load_paths('cv_dev'),dev,C)),C['cv_service'])
        self.assertFalse(set(cv.cases()).intersection(cv.cases(True)))
        self.assertEqual(len(set(cv.cases(True))),96)
        self.assertEqual(ex.service(C,'parallel',128*2**20*1.36,True),(0.5,4000))
        self.assertEqual(ex.service(dict(C,l2_mib=0),'serial',4096,True)[0],1)

    def test_cv_endpoints(self):
        import cvbench as cv
        old = json.loads(Path('v1/pre_cv_pr9579.json').read_text())
        n,t=3,2
        key=cv.endpoints(C,n,t)
        measured={(2*n if op=='contiguous' else n,t,0,op,1):3 for op in ('contiguous','bmm128','parallel','serial')}
        result = next(cv.compare([key],measured,C))
        for op,label in [('contiguous','vec'),('bmm128','cube'),('serial','serial'),('parallel','parallel')]:
            for cfg,version in [(old,'old'),(C,'new')]:
                pred=ex.predict(cfg,2*n if label=='vec' else n,t,op)
                self.assertAlmostEqual(result[label+'_'+version],pred['us'])
        self.assertEqual(len(list(cv.summary([result]))),5)

    def test_cv_commands(self):
        import cvbench as cv
        import shutil
        with tempfile.TemporaryDirectory() as tmp,chdir(tmp),redirect_stdout(io.StringIO()):
            for name in ['pr9579.json','cv_test_measured.csv','cv_dev_measured.csv','cv_dev_paths.csv']:
                shutil.copy(ROOT/name,'.')
            with patch.object(sys,'argv',['cvbench.py','--reuse']):
                runpy.run_path(str(ROOT/'cvbench.py'),run_name='__main__')
            with patch.object(sys,'argv',['cvbench.py','--test']),patch('extended.schedule',return_value=50000):
                runpy.run_path(str(ROOT/'cvbench.py'),run_name='__main__')
            self.assertTrue(Path('cv_test_summary.csv').exists())
            Path('cv_test_paths.csv').write_text('groups,tiles')
            with self.assertRaises(ValueError):
                cv.evaluate(True)

    def test_layer_ops(self):
        from extended import CUBE, NEW_OPS, Stream, predict
        from layers import trace_case
        from multisim import TILE
        self.assertEqual(len(NEW_OPS), 17)
        for op in NEW_OPS:
            if op not in CUBE:
                self.assertIn(op, C['vector_cost'])
                r = predict(C, 1, 32, op, hot=0)
                self.assertGreater(r['us'], 0)
                self.assertEqual(r['bytes'],
                                 (3 if op in ('sub','div','max','min') else 2)
                                 * TILE * 32)
        expected = {
            'bmm128x128x64': 2621440,
            'bmm64x128x128': 2621440,
            'bmm128x256x64': 4194304,
        }
        for op, nbytes in expected.items():
            self.assertEqual(predict(C, 1, 32, op)['bytes'], nbytes)
        self.assertLess(Stream(C, False, 28, 32, 'sub', hot=1).footprint,
                        Stream(C, False, 28, 32, 'sub', hot=0).footprint)
        self.assertLess(Stream(C, False, 28, 32, 'bmm128x128x64', hot=1).footprint,
                        Stream(C, False, 28, 32, 'bmm128x128x64', hot=0).footprint)
        c = dict(C, mmad_issue_cycles=50)
        self.assertGreater(predict(c, 1, 32, 'bmm128x128x64')['us'],
                           predict(C, 1, 32, 'bmm128x128x64')['us'])
        s, phases = trace_case(C, 'sub', cores=1, tiles=4, hot=1)
        self.assertEqual(len(phases), 8)
        self.assertLess(phases[(0, 0)][0], phases[(0, 1)][0])

    def test_cv_summary(self):
        with (ROOT / 'cv_summary.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 15)
        self.assertEqual({r['op'] for r in rows},
                         {'cv_mm_add', 'cv_mm_relu', 'cv_mm_sigmoid',
                          'cv_mm_tanh', 'cv_mm_silu'})
        self.assertEqual({int(r['blocks']) for r in rows}, {1, 8, 28})
        self.assertLess(max(abs(float(r['err_block_pct'])) for r in rows), 10)
        with (ROOT / 'cv_validation.csv').open(newline='') as f:
            validation = list(csv.DictReader(f))
        self.assertTrue(validation)
        self.assertLessEqual(max(float(r['max_abs_err']) for r in validation), 1e-6)

    def test_trace_cores(self):
        with (ROOT / 'trace_ticks.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 320)
        self.assertEqual({int(r['core']) for r in rows}, set(range(8)))
        self.assertEqual({int(r['tile']) for r in rows}, {0, 1, 2, 3})

    def test_complex_ops(self):
        import complex_model
        self.assertEqual(len(complex_model.CASES), 13)
        self.assertGreater(complex_model.peak_flops(C), 3e14)
        with (ROOT / 'complex_measured.csv').open(newline='') as f:
            raw = list(csv.DictReader(f))
        self.assertEqual(len(raw), 13 * 21)
        self.assertEqual({r['op'] for r in raw}, set(complex_model.CASES))
        self.assertTrue(all(int(r['sample']) in range(21) for r in raw))
        with (ROOT / 'complex_summary.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 13)
        for row in rows:
            name = row['op']
            self.assertEqual(int(row['samples']), 21)
            self.assertGreater(float(row['median_us']), 0)
            self.assertGreater(float(row['roofline_us']), 0)
            self.assertGreater(float(row['measured_over_roofline']), 0)
            self.assertEqual(int(row['flops']), complex_model.CASES[name]['flops'])
            self.assertEqual(int(row['bytes']), complex_model.CASES[name]['bytes'])

    def test_fused_pipe(self):
        data = json.loads((ROOT / 'fused_pipe.json').read_text(encoding='utf-8'))
        self.assertEqual(set(data), {'mha_bhsd', 'mhc_post'})
        self.assertAlmostEqual(data['mha_bhsd']['task_us'], 11.283, places=3)
        self.assertAlmostEqual(data['mhc_post']['task_us'], 121.283, places=3)
        self.assertAlmostEqual(data['mha_bhsd']['sim_pipeline_us'], 13.523, places=3)
        self.assertAlmostEqual(data['mhc_post']['sim_pipeline_us'], 143.224, places=3)
        for key, n_groups in (('mha_bhsd', 6), ('mhc_post', 3)):
            item = data[key]
            self.assertGreater(item['max_us'], item['task_us'])
            self.assertEqual(len(item['measured']), n_groups)
            self.assertTrue(all(g['rows'] for g in item['measured']))
            self.assertTrue(any(
                bar for g in item['measured'] for row in g['rows']
                for bar in row['bars']
            ))
            self.assertTrue(any(
                bar for g in item['sim'] for row in g['rows']
                for bar in row['bars']
            ))
        self.assertEqual(len(data['mhc_post']['sim']), 4)
        with (ROOT / 'fused_pipe_summary.csv').open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual({r['op'] for r in rows}, {'mha_bhsd', 'mhc_post'})
        self.assertTrue((ROOT / 'fused_pipe_attn_trace.json.gz').exists())
        self.assertTrue((ROOT / 'fused_pipe_mhc_trace.json.gz').exists())
