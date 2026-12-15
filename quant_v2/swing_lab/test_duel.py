import unittest
from types import SimpleNamespace
import numpy as np
from .duel import paired_loss, fit_rank, ranks_by_year
from .shortlist import model,Table
from .hybrid import summarize_day


class RankingTests(unittest.TestCase):
    def test_gradient_and_date_invariance(self):
        rng = np.random.default_rng(948)
        z = rng.normal(size=(40,4))
        y = rng.uniform(-.16,.20,size=(4,10))
        y[0] = 0.
        v,d = paired_loss(z,y)
        for k in range(40):
            step = np.zeros_like(z)
            step[k,0] = 1.e-5
            a,b = paired_loss(z+step,y)[0],paired_loss(z-step,y)[0]
            self.assertAlmostEqual((a-b)/2.e-5,d[k,0],places=7)
        self.assertEqual(np.abs(d[:10]).sum(),0.)
        z[:,0] += np.repeat(np.arange(4),10)
        self.assertAlmostEqual(v,paired_loss(z,y+np.arange(4)[:,None])[0])

    def test_rank_positive_control_and_unseen_label(self):
        rng = np.random.default_rng(944)
        x = rng.normal(size=(3000,4))
        y = x[:,1]*.09 + np.repeat(rng.normal(size=300)*.22,10)
        m = model('mlp',184,4,None)
        history = fit_rank(m,x[:2400],y[:2400].reshape(-1,10))
        self.assertLess(history[-1],history[0])
        z = m.forward(x[2400:])[0][:,0]
        stat = [summarize_day(a,b)[1] for a,b in zip(y[2400:].reshape(-1,10),z.reshape(-1,10))]
        self.assertGreater(np.mean(stat),.9)
        t = np.repeat(np.arange(300),10)
        db = SimpleNamespace(year=np.repeat([2017,2018,2019],100))
        table = Table(t,None,x,rng.normal(size=(3000,6,3)),y,False)
        def predict():
            return ranks_by_year(db,table,('lstm','gru'),[2019],(184,),epochs=1,trace=False)
        a = predict()
        table.y[1800:] = -1.
        table.seq[2010:] = 80.
        b = predict()
        for kind in a:
            np.testing.assert_array_equal(a[kind][:2010],b[kind][:2010])
