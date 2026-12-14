import unittest
import numpy as np
import investor_input as source
import investor_study as study
import b_web


class StudyTest(unittest.TestCase):
    def test_observations(self):
        row=dict(bsop_date1='2026/12/11',acml_vol='1,100',frgn_ntby_qty='-20',program='0',gigwan='+15')
        self.assertEqual(source.clean([row,dict(row,bsop_date1='20261214')]),[('20261211',1100,-20,15,0)])
        self.assertFalse(source.clean([row,dict(row,program='50')]))
        self.assertFalse(source.clean([dict(row,program='-')]))

    def test_indicators(self):
        batch=np.tile([100.,10.,20.,-15.],(2,20,1))
        batch[1,-5:]=[100,-20,-5,-5]
        res=study.raw_factors(batch,np.array([0.,.1]))
        self.assertEqual(res.shape,(2,20))
        np.testing.assert_allclose(res[0,:6],[.1,.1,.1,0.,1.,1.])
        np.testing.assert_allclose(res[1,:6],[-.2,-.2,.025,-.3,-1.,.2])
        np.testing.assert_allclose(res[:,18:20],[[1.,0.],[-1.,-.125]])
        batch[:,:,1]*=1000
        self.assertTrue(np.isfinite(study.raw_factors(batch,np.zeros(2))).all())

    def test_no_future_or_stale_trades(self):
        rng=np.random.default_rng(181)
        ids=np.arange(60)
        bars=np.ones((30,60,6))
        v=rng.standard_normal((30,60,4))
        v[:,:,0]=100
        v[10,0,1]=np.nan
        bars[:11,5,0]=2
        a,ok=study.lagged(25,ids,bars,v,1)
        self.assertEqual(ok.sum(),58)
        np.testing.assert_array_equal(a[[0,5]],0.)
        v[25:]+=5
        bars[25:,:,2:]*=3
        np.testing.assert_array_equal(a,study.lagged(25,ids,bars,v,1)[0])
        with self.assertRaises(ValueError):
            study.lagged(25,ids,bars,v,0)

    def test_b_model_and_penalty(self):
        x=np.random.default_rng(722).normal(size=(120,50))
        a=b_web.design(x)
        np.testing.assert_array_equal(study.basis(a[:,:50],(x[:,[20,21]]>0).mean(0)),a)
        gram=np.eye(350)
        w,u=study.annual(gram,np.ones(350))
        np.testing.assert_allclose(w,u[:250])
        np.testing.assert_allclose(w,1/1.03)


if __name__=='__main__':
    unittest.main()
