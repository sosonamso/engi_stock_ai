"""Offline estimator, time-order, deduplication and sealed inference checks."""
import datetime as dt
import io
import unittest
import tempfile
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

import factors
import score10 as sc
import train10 as m
from test_archive import Memory


def fixtures():
    rng=np.random.default_rng(13042)
    keys=[(j%2,('%06d'%j).encode()) for j in range(110)]
    for yr in range(2014,2027):
        for j in range(36):
            date=(dt.date(yr,1,1)+dt.timedelta(days=j)).strftime('%Y%m%d')
            x=rng.normal(size=(len(keys),50))
            x[:,3]=-x[:,0]
            prices={k:('all',100.,100+rng.normal()) for k in keys}
            if j==15:
                prices[keys[5]]=None
            take=[k for k,i in enumerate(keys) if prices[i] is not None]
            yield date,prices,[keys[k] for k in take],x[take],np.array(take)%10


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.days,cls.last,cls.counts=m.history(fixtures())

    def test_percentile(self):
        x=np.array([[1.,1.],[1.,2.],[3.,3.],[4.,4.]])
        np.testing.assert_allclose(sc.percentiles(x),[[-.5,-.75],[-.5,-.25],[.25,.25],[.75,.75]])

    def test_leakage(self):
        train,test=m.split(self.days,2019)
        self.assertLess(train[-1].exit,test[0].date)
        self.assertEqual(len(test),26)
        self.assertTrue(all(d.exit<'20200101' for d in test))
        self.assertEqual(len(self.days),36*13-10)
        self.assertEqual(self.counts,[468,51467,0,1100])

    def test_pruning(self):
        seq,drops=m.select(self.days[:22])
        self.assertEqual(len(seq),49)
        self.assertTrue((3 in seq)^(0 in seq))
        self.assertAlmostEqual(drops[0][2],1.)
        self.assertFalse(any(i==j for i,j,_ in drops))

    def test_solver(self):
        train=self.days[:25]
        seq,_=m.select(train)
        w=m.candidate_models(train,seq,m.CONFIGS)
        z=sc.basis(self.days[26].x[:,seq],'cross')@w
        for i,config in enumerate(m.CONFIGS):
            fit=m.fit(train,seq,config)
            np.testing.assert_allclose(z[:,i],m.pred(fit,self.days[26]),atol=1e-11)

    def test_storage(self):
        seq,_=m.select(self.days)
        model=m.fit(self.days,seq,('cross',12,.03))
        store=Memory()
        stamp,_,keys,x,_=self.last
        m.seal_model(store,'example',model,stamp,x)
        new,digest=sc.read_model(store,'example',stamp)
        np.testing.assert_array_equal(sc.predict(new,x),sc.predict(model,x))
        self.assertNotIn(b'weights',store.data[1])
        with self.assertRaises(ValueError):
            m.seal_model(store,'example',{**model,'first':'00000000'},stamp,x)
        with self.assertRaises(ValueError):
            sc.predict(new,x[:80])

    def test_private_download(self):
        stamp,_,_,x,_=self.last
        store=Memory()
        model=m.fit(self.days,list(range(10)),('cross',8,.03))
        receipt=m.seal_model(store,'example',model,stamp,x)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/next(iter(store.assets))
            path.write_bytes(store.data[1])
            restored,digest=sc.offline_model(path,'example')
            self.assertEqual(receipt['digest'],digest)
            np.testing.assert_array_equal(sc.predict(model,x),sc.predict(restored,x))
            path.write_bytes(store.data[1][:-1])
            with self.assertRaises(ValueError):
                sc.offline_model(path,'example')

    def test_end_to_end(self):
        stamp,_,keys,x,_=self.last
        arr=np.zeros(len(x),dtype=factors.DTYPE)
        arr['values']=x
        arr['market'],arr['ticker']=zip(*keys)
        dest=io.StringIO()
        store=Memory()
        with patch.object(m.ic,'stream',return_value=fixtures()),patch.object(sc,'latest',return_value=(stamp,arr)),redirect_stdout(dest):
            m.run(store,'example')
        self.assertIn('ML_COMPLETE',dest.getvalue())
        self.assertNotIn('weights',dest.getvalue())
        self.assertNotIn('example',dest.getvalue())
        self.assertEqual(len(store.assets),1)


if __name__=='__main__':
    unittest.main()
