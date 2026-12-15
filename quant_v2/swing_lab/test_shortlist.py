from types import SimpleNamespace
import unittest
import numpy as np
from .shortlist import Table, blend, fold, make_tables, normalize, shuffled, train_years
from .network import expected
from .diagnostics import auc
from .contest import resampled_auc
from .gate import calendar_mask


class ShortlistTests(unittest.TestCase):
    def test_no_response_leakage_or_extra_candidates(self):
        days,n = 180,14
        rng = np.random.default_rng(268)
        t = np.repeat(np.arange(days),n)
        db = SimpleNamespace(year=np.repeat([2016,2017,2018,2019],45),
             t=t, sid=np.tile(np.arange(n),days), x=np.ones((len(t),50)),
             base=rng.normal(size=len(t)), net=rng.normal(size=len(t)),
             z=rng.normal(size=(len(t),50)), breadth=rng.random((days,2)), allowed=np.ones(days,bool),
             tape=np.ones((len(t),7)), lut=np.arange(len(t)).reshape(days,n))
        # The first synthetic day has a full trailing window that predates the first label year.
        db.year[60:65]=2016
        db.x[:,32] = np.tile(np.arange(1,15),days)
        top = [list(range(j*n+10,j*n,-1)) if j>=60 else [] for j in range(days)]
        stock,daily = make_tables(db,top)
        self.assertEqual(stock.x.shape,(1200,55))
        self.assertEqual(daily.seq.shape,(120,60,8))
        self.assertEqual(list(daily.indices[0]%n),list(range(8,0,-1)))
        db.net[:] = np.nan
        alt,other = make_tables(db,top)
        for a,b in [(stock,alt),(daily,other)]:
            np.testing.assert_array_equal(a.indices,b.indices)
            np.testing.assert_array_equal(a.seq,b.seq)
            np.testing.assert_array_equal(a.x,b.x)

    def test_dense_and_recurrent_forecast_time_boundaries(self):
        rng = np.random.default_rng(6234)
        db = SimpleNamespace(year=np.repeat(np.arange(2016,2027),60),days=660)
        t = np.arange(660)
        a = Table(t,t,rng.normal(size=(660,5)),rng.normal(size=(660,60,3)),
                  rng.choice([-.1,.14],660),True)
        train,test = fold(db,a,2019)
        self.assertEqual((train[-1],test[0]),(159,180))
        def fit():
            return train_years(db,a,('lstm','gru','cnn','mlp','linear'),(184,),end=2019,
                               trace=False,epochs=1)[0]
        x = fit()
        a.y[160:] = .7
        a.seq[181:] = 200
        y = fit()
        for k in x:
            np.testing.assert_array_equal(x[k][180],y[k][180])
        val = np.arange(660)/660
        orig = calendar_mask(db,a,val,'decile')
        val[361:420] = -1000
        self.assertEqual(orig[360],calendar_mask(db,a,val,'decile')[360])

    def test_controls_and_conditional_average(self):
        rng = np.random.default_rng(777)
        x = rng.normal(size=(36,60,8))
        s = shuffled(x)
        np.testing.assert_array_equal(x[:,-5:],s[:,-5:])
        np.testing.assert_array_equal(np.sort(x,axis=1),np.sort(s,axis=1))
        a,b = normalize(np.ones((3,5)),np.zeros((1,5)))
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
        p = rng.random((3,10,4))
        np.testing.assert_allclose(expected(blend(p)),np.mean([expected(v)for v in p],axis=0))

    def test_auc_with_ties_and_repeated_days(self):
        p = np.array([.1,.7,.3,.3,.3,.6])
        y = np.array([1,-1,1,-1,1,1])
        w = np.array([[1,2,1,0,3,4],[1,1,1,1,1,1],[2,0,0,4,0,1]])
        result = resampled_auc(y,p,w)
        np.testing.assert_allclose(result,[auc(np.repeat(y,d),np.repeat(p,d))for d in w])
