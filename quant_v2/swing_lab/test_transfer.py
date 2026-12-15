import unittest
import numpy as np
from .transfer import adapt
from .universe import model_for


class AdaptationTests(unittest.TestCase):
    def test_update_retains_fit_and_does_not_relabel_output(self):
        rng = np.random.default_rng(501)
        x = rng.normal(size=(100,53)).astype('f4')
        y = rng.choice([-.08,.13],100).astype('f4')
        m = model_for('mlp',721)
        m.fit(x,y,epochs=2)
        step = m.step
        before = m.predict(x)
        adapt(m,x,y,epochs=1,lr=0)
        np.testing.assert_array_equal(m.predict(x),before)
        adapt(m,x,y)
        self.assertEqual(m.step,step+3)
        self.assertGreater(np.abs(m.predict(x)-before).mean(),0)
