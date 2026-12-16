import csv,io,unittest
from collections import Counter
import numpy as np
import clean
from .volumes import filtered,investor,measure


def payload(value,flag,seg='20180102'):
    f=io.StringIO()
    w=csv.writer(f)
    w.writerow(clean.COLUMNS)
    w.writerow(['20261216','KOSPI','100001','a',10000,10000,10000,10000,10000,1,1,1,
                'OK','COMMON',10000,'',seg,2,20000,20000,20000,20000,5000,300,value,flag])
    return f.getvalue().encode()


class VolumeAudit(unittest.TestCase):
    def test_parse(self):
        x='ticker,date,acml_vol,frgn\n100010,20261214,12,5\n'
        self.assertEqual(investor(x.encode(),'20261214'),{'100010':12})
        with self.assertRaises(ValueError):investor(x.encode(),'20261216')
        with self.assertRaises(ValueError):
            investor((x+'100010,20261214,1,0\n').encode(),'20261214')

    def test_resize(self):
        key={'100001':20000}
        history=Counter()
        x,s=filtered(payload(1.992e9,0),key,history,True)
        row=list(csv.reader(io.StringIO(x.decode())))[1]
        self.assertEqual(row[-1],'0')
        self.assertEqual(float(row[22]),10000.)
        self.assertEqual(float(row[24]),1.997e9)
        _,a=filtered(payload(1.992e9,0),key,history,True)
        self.assertEqual(a['added'],1)
        _,a=filtered(payload(1.992e9,0,'new'),key,history,True)
        self.assertEqual(a['added'],0)
        _,a=filtered(payload(1.998e9,0),key,Counter(),False)
        self.assertEqual(a['added'],0)
        _,a=filtered(payload(2.001e9,1),{},Counter(),True)
        self.assertEqual((a['kept'],a['missing']),(1,1))

    def test_same(self):
        rng=np.random.default_rng(123)
        x=rng.random((120,50))
        i=np.arange(len(x))
        result=measure(x,i,x,i,rng.random(250))
        self.assertEqual(result['sameRank'],10)
        self.assertAlmostEqual(result['rankCorr'],1.)
        self.assertEqual(result['shift10'],0)
