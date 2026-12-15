import unittest
from types import SimpleNamespace
import numpy as np
from .universe import model_for, comparison_pool, inputs


class UniverseChecks(unittest.TestCase):
    def test_matched_eligible_training_dates(self):
        t=np.repeat(np.arange(50),100)
        db=SimpleNamespace(t=t,ptr=np.arange(51)*100,net=np.ones(len(t)),days=50)
        db.net[::13]=np.nan
        rows=[list(range(k,k+10)) if k%400 else [] for k in range(0,len(t),100)]
        p=comparison_pool(db,rows)
        self.assertEqual(set(p['other']%100)&set(range(10)),set())
        self.assertTrue(np.isfinite(db.net[p['other']]).all())
        self.assertEqual(max(t[p['only']]),29)
        np.testing.assert_array_equal(t[p['only']],t[p['other']])
        np.testing.assert_array_equal(p['other'],comparison_pool(db,rows)['other'])

    def test_compatible_float32_inputs(self):
        rng=np.random.default_rng(41)
        x=rng.normal(size=(80,53)).astype('f4')
        z=rng.normal(size=(80,12,6)).astype('f4')
        y=rng.choice([.10,-.05],80)
        for kind in ('lstm','gru','mlp','cnn'):
            m=model_for(kind,184)
            seq=z if kind!='mlp' else None
            m.fit(x,y,seq,batch=40,epochs=1)
            self.assertTrue(np.isfinite(m.predict(x,seq)).all())
