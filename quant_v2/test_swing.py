"""Synthetic OHLC cases for fills, training labels, ledgers and rebounds."""
import unittest
import numpy as np
import swing_sim as sim
from swing_data import barrier,industry

def tape(n=24):
    dates=['202401%02d'%(v+1) for v in range(n)]
    bars=np.tile([1,100,100,102,98,100],(n,10,1)).astype(float)
    return bars,dates

class Tests(unittest.TestCase):
    def test_panel_keys(self):
        import clean,factors
        from swing_data import frame
        buf,writer=clean.table(clean.COLUMNS)
        row=['20240304','KOSPI','123450','EX',100,110,90,101,10,1000,100,10,
             'OK','COMMON',100,'NORMAL','20190101',1,100,110,90,101,10,256,9999999999,0]
        writer.writerow(row)
        frame(row[0],buf.getvalue().encode(),np.zeros(0,dtype=factors.DTYPE))
        buf,writer=clean.table(clean.COLUMNS)
        row[-1]=1
        writer.writerow(row)
        arr=np.zeros(1,dtype=factors.DTYPE)
        arr['ticker'][0]=b'123450'
        t,lookup=frame(row[0],buf.getvalue().encode(),arr)
        self.assertEqual(t[1][(0,b'123450')][1:],(100,101,110,90,100))
        self.assertEqual(len(lookup),1)
        with self.assertRaises(ValueError):
            frame(row[0],buf.getvalue().encode(),np.zeros(0,dtype=factors.DTYPE))
    def test_events(self):
        self.assertEqual(sim.event(.8,1.3,.7,.93,1.15),('stop',.8))
        self.assertEqual(sim.event(1.2,1.3,.7,.93,1.15),('target',1.2))
        self.assertEqual(sim.event(1.,1.3,.7,.93,1.15),('stop',.93))
        self.assertEqual(sim.event(1.,1.14,.94,.93,1.15),('',0.))
    def test_tax(self):
        self.assertEqual(sim.tax('20251229'),.002)
        self.assertEqual(sim.tax('20251226'),.0015)
        self.assertEqual(sim.tax('20190529'),.003)
    def test_labels(self):
        a=np.ones((6,20,4),float)
        a[0,0,2]=1.15;a[1,1,3]=.93
        a[2,1,3]=.93;a[2,1,2]=1.15
        a[3,3]=np.nan
        a[4,0,0]=1.2;a[4,0,3]=.90
        np.testing.assert_equal(barrier(a,.15,.07,20),[1,2,2,-1,1,0])
    def test_ledger(self):
        b,d=tape()
        result=sim.account((b,d),{0:list(range(10))},'D',d[0],d[-1])
        self.assertEqual(result['trades'],10)
        self.assertEqual(result['life'],20)
        self.assertAlmostEqual(result['avg'],.9995*(1-.00015-.0018)/(1.0005*1.00015)-1)
        self.assertAlmostEqual(result['ret'],result['avg'],places=6)
        self.assertAlmostEqual(result['dd'],result['ret'])
        b[4,0,0]=2
        result=sim.account((b,d),{0:[0]},'D',d[0],d[-1])
        self.assertEqual(result['unknown'],1)
        self.assertLess(result['avg'],-.3)
    def test_rebound(self):
        b,d=tape()
        b[1,0,4]=92
        b[2,0,3]=119
        m=sim.matched((b,d),{0:[0]},d[0],d[-1])
        self.assertEqual(m['D']['early'],1)
        self.assertEqual(m['D']['later15'],1)
        self.assertEqual(m['D10']['target'],1)
        self.assertEqual(m['D']['fast_recover'],1)
        self.assertEqual(m['D10']['paired_target'],1)
        self.assertEqual(m['D10']['paired_better'],1)
        self.assertEqual(m['D']['paired_d'],m['D']['paired_net'])
        b[1,0,3]=120;b[2,0,3]=101
        m=sim.matched((b,d),{0:[0]},d[0],d[-1])
        self.assertEqual(m['D']['later15'],0)
        self.assertEqual(m['D']['ambig'],1)
    def test_trailing(self):
        b,d=tape()
        b[1,0,3]=125
        a=sim.account((b,d),{0:[0]},'E',d[0],d[-1])
        self.assertEqual(a['life'],2)
        a=sim.account((b,d),{0:[0]},'F',d[0],d[-1])
        self.assertEqual(a['partial'],1)
        self.assertAlmostEqual(a['avg'],.0218,places=3)
    def test_censor_and_lock(self):
        b,d=tape()
        b[1,0,3:5]=100
        self.assertEqual(sim.account((b,d),{0:[0]},'D',d[0],d[-1])['trades'],1)
        b[1,0,1:]=[129,105,130,99,129]
        self.assertEqual(sim.account((b,d),{0:[0]},'D',d[0],d[-1])['trades'],0)
        self.assertEqual(sim.account((b,d),{0:[0]},'D',d[0],d[-1],lag=2)['trades'],1)
    def test_stop_can_be_costly(self):
        b,d=tape()
        b[1,0,4]=92
        b[2,0,4]=86
        b[3,0,3]=125
        m=sim.matched((b,d),{0:[0]},d[0],d[-1])
        self.assertEqual(m['D10']['paired_stop'],1)
        self.assertEqual(m['D10']['paired_worse'],1)
        self.assertEqual(m['D15']['paired_better'],1)
        self.assertEqual(m['D']['fast_target'],1)
        b[2,0,0]=2
        m=sim.matched((b,d),{0:[0]},d[0],d[-1])
        self.assertEqual(m['D']['early'],1)
        self.assertEqual(m['D10']['paired'],0)
    def test_industry(self):
        keys=[(0,('%06d'%i).encode()) for i in range(25)]
        book={k[1].decode():['firm',str(i//5)] for i,k in enumerate(keys)}
        names={k:'firm' for k in keys}
        z=np.tile(np.arange(25)[:,None],(1,4))
        x=industry(keys,names,book,z)
        self.assertGreater(x[-1],x[0])
        names[keys[0]]='renamed'
        self.assertFalse(np.isfinite(industry(keys,names,book,z)[0]))
if __name__=='__main__':
    unittest.main()
