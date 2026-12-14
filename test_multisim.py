import json
import unittest
from pathlib import Path
from multisim import simulate, route, TILE, suite
from report import compare

C = json.loads(Path('pr9579.json').read_text())


class Tests(unittest.TestCase):
    def test_xy(self):
        self.assertEqual(route(8,17,7), ((8,9),(9,10),(10,17)))
        self.assertEqual(route(7,7,7), ())

    def test_flow(self):
        r = simulate(C,8,2,1,'add',1)
        self.assertEqual(r['bytes'], 8*2*3*TILE)
        self.assertLess(r.get('hbm_bytes',0),1)
        self.assertGreater(r['group_wait_ns'],0)
        self.assertGreater(r['byte_hops'],0)

    def test_shared(self):
        c = dict(C,l2_mib=0)
        a = simulate(c,28,4,0,'mul',1)
        self.assertEqual(a['bytes'],a['hbm_bytes'])
        for key in ('hbm_GBs','link_GBs','port_GBs'):
            b = simulate(dict(c,**{key:10}),28,4,0,'mul',1)
            self.assertGreater(b['us'],a['us'])

    def test_chain(self):
        a = simulate(C,8,3,1,'mul',1)
        b = simulate(C,8,3,1,'chain',1)
        self.assertAlmostEqual(b['us'],2*a['us'],places=5)
        self.assertAlmostEqual(b['bytes'],2*a['bytes'],places=4)

    def test_delta(self):
        def run(r):
            return simulate(C,1,2,1,'add',r)['us']
        self.assertAlmostEqual(run(65)-run(1),4*(run(17)-run(1)))

    def test_compare(self):
        data = {k:k[0]+k[-1]+2-k[2] for k in suite()}
        rows = list(compare(data,data))
        self.assertEqual(len(rows),31)
        self.assertTrue(all(r[-1]==0 for r in rows))
        self.assertTrue(all(r[-1] is None for r in compare(data)))

    def test_limits(self):
        for n in (0,57):
            with self.assertRaises(ValueError):
                simulate(C,n,1,0,'mul',1)

    def test_device_gate(self):
        from collect import idle
        s = ('| 2 | Ascend950PR | OK | 200 |\n'
             '|   |   | 0000:8B:00.0 | 0   0 / 0   6200 / 131072 |\n'
             '| No running processes found in NPU 2  |')
        self.assertTrue(idle(s,2))
        self.assertFalse(idle(s,1))
        self.assertFalse(idle(s.replace('| 0   0','| 100   0'),2))
        self.assertFalse(idle(s+'\n| 2 | 12345 | python |',2))
        self.assertFalse(idle('',2))

    def test_cube(self):
        a = simulate(C,28,64,0,'mm',1)
        self.assertEqual(a['bytes'],28*64*128*1024)
        self.assertAlmostEqual(a['hbm_bytes']/a['bytes'],a['miss_weight'])
        self.assertGreater(a['l1_l0_ns_per_lane'],0)
        b = simulate(C,28,64,0,'mm_add',1)
        self.assertAlmostEqual(b['bytes'],a['bytes']*2,places=4)
        self.assertGreater(b['us'],a['us'])
        with self.assertRaises(ValueError):
            simulate(C,29,64,0,'mm',1)
        with self.assertRaises(ValueError):
            simulate(dict(C,l0c_kib=32),1,1,0,'mm',1)

    def test_cube_delta(self):
        def run(r):
            return simulate(C,1,2,1,'mm',r)['us']
        self.assertAlmostEqual((run(17)-run(1))/32,537/1650+0.02)

    def test_residency_curve(self):
        from multisim import miss_weight
        for cube in (True,False):
            weights = [miss_weight(C,m*2**20,cube) for m in (1,64,127,128,129,256)]
            self.assertTrue(all(x<y for x,y in zip(weights,weights[1:])))
            self.assertLess(weights[4]-weights[2],0.03)
            self.assertEqual(miss_weight(dict(C,l2_mib=0),10,cube),1)

    def test_old_config(self):
        old = json.loads(Path('v1/pr9579.json').read_text())
        self.assertAlmostEqual(simulate(old,1,64,1,'mm',1)['us'],106.57806430406117)

    def test_validation_pairs(self):
        from validate import grid, differences
        for arch,count in [('AIC',14),('AIV',20)]:
            cases = list(grid(arch,True))
            self.assertEqual(len(cases),count)
            d = dict(differences(arch,{k:1 for k in cases}))
            self.assertEqual(sum(k[0]=='NoC' for k in d),count//2-1)
            self.assertTrue(all(v==0 for k,v in d.items() if k[0] in ('Storage','NoC')))
