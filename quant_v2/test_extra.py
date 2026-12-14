import json
import unittest
import numpy as np
import extra_study as study
import extra_public as data

class Extra(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(data.kst('2026-08-02T23:30:00Z'),'20260803083000')
        days=['20260803','20260804','20260805','20260806']
        f={days[0]:['20260803190000',{}],days[1]:['20260805083000',{}]}
        self.assertEqual(study.recent_flow(days,1,f,'20260805083000')[1],1)
        self.assertEqual(study.recent_flow(days,1,f,'20260805083001')[1],0)
        self.assertEqual(study.recent_flow(days,3,{days[0]:f[days[0]]},'20260807083000')[1],-1)
    def test_accounting(self):
        old=dict(end='2025-06-30',filed='2025-08-01',revenue=10,operatingIncome=-1)
        new=dict(end='2026-06-30',filed='2026-08-11',revenue=20,operatingIncome=3)
        sample={'companies':{'000001':{'quarters':[old,new]}}}
        self.assertFalse(data.earnings(sample,'20260810'))
        self.assertEqual(data.earnings(sample,'20260811')['000001'],[1,.25,'20260630'])
        old['revenue']=0
        self.assertFalse(data.earnings(sample,'20260811'))
    def test_public(self):
        read='# snapshot 2026-08-14\nticker,market,last_close,f_5d_sh,i_5d_sh\n000001,KOSPI,550,30,-20\n000002,KOSPI,450,,0'
        d=data.flow(read,'2026-08-14')
        self.assertEqual(len(d),1)
        with self.assertRaises(ValueError):data.flow(read,'2026-08-17')
        row=[('000001',540,2000,.2)]
        (f,i),n=study.resolve('',row,[0],d,{'000001':550})
        np.testing.assert_allclose([f[0],i[0]],[.015,-.01])
        self.assertTrue(np.isnan(study.resolve('',row,[0],d,{'000001':540})[0]).all())
    def test_missing(self):
        x=np.arange(80.)
        z=x.copy()
        z[0]=np.nan
        s,ok=study.add(x,[z,x])
        self.assertFalse(ok[0])
        self.assertEqual(s[0],study.rank(x)[0])
        y=-x.copy()
        y[-1]=np.nan
        r=study.pair(x,x,y,x,np.ones(80,bool))
        self.assertEqual(r[6:], [10,1,1])
        self.assertAlmostEqual(r[2],-1.)
        self.assertEqual(r[4],r[5])
    def test_rolling(self):
        days=['01','02','03','04','05']
        flows={d:[d,{'x':[100,10,-5,0,2,-1]}] for d in days}
        self.assertEqual(study.five_valid(flows,days,4,'06'),{'x'})
        self.assertFalse(study.five_valid(flows,days,4,'05'))
        flows['03'][1]['x'][4]=0
        self.assertFalse(study.five_valid(flows,days,4,'06'))
    def test_future(self):
        bars=np.ones((3,35,6))
        bars[1,1,1]=1.29
        bars[2,2,0]=2
        bars[2,3,2]=1.05
        r=study.result(bars,0,np.arange(35),2,'20260911')
        self.assertTrue(np.isnan(r[1:3]).all())
        self.assertTrue(.046<r[3]<.047)
        self.assertTrue(-.004<r[0]<-.003)

if __name__=='__main__':
    unittest.main()
