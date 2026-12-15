from types import SimpleNamespace
import unittest
import numpy as np
from .choice import targets,decision,forecast
from .shortlist import Table
from .test_account import fixture,bar
from .stages import STAGES


class ChoiceTests(unittest.TestCase):
    def test_only_training_labels_depend_on_earlier_fills(self):
        db = fixture({1:bar(100,108,111),2:bar(100,91),3:bar(88,90)})
        db.days = db.n = len(db.t)
        table = SimpleNamespace(indices=np.arange(2),y=np.array([.01,np.nan]))
        r = targets(db,table)
        self.assertGreater(r['all10'][0],.2)
        self.assertTrue(np.isnan(r['all13']).all())
        choose,_ = decision(db,table,np.array([-.04,.08]),'all10')
        self.assertEqual(choose(0),STAGES['all15'])
        self.assertEqual(choose(1),STAGES['all10'])

    def test_signal_does_not_require_future_fill(self):
        rng = np.random.default_rng(107)
        t = np.arange(600)
        db = SimpleNamespace(year=np.repeat([2018,2019],300),n=len(t))
        table = Table(t,t,rng.normal(size=(len(t),12)),None,rng.normal(size=len(t)),False)
        def predict():
            return forecast(db,table,[2019],trace=False)
        a = predict()
        table.y[280:] = np.nan
        table.x[301:] = 1000.
        b = predict()
        for key in a:
            self.assertEqual(a[key][300],b[key][300])
            self.assertTrue(np.isfinite(b[key][300:]).all())
