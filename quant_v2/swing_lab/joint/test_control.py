import unittest
import numpy as np
from .control import methods, run_one, paths, contrasts
from .test_reserve import sample


class RiskControl(unittest.TestCase):
    def test_initial_cash_and_first_loss(self):
        nav=np.array([[[.8,.7],[1.,.9],[.95,1.05],[.75,.8]]])
        changes=np.diff(np.log(nav),axis=1,prepend=0.)
        gr,dd=paths(changes)
        np.testing.assert_allclose(np.exp(gr),[[.75,.8]])
        np.testing.assert_allclose(np.exp(dd),[[.75,.7]])

    def test_paired_duplicate_paths(self):
        keys=list(methods(*sample()[1:]))
        arr=np.tile(np.linspace(-.001,.001,150)[:,None],(1,len(keys)))
        for row in contrasts(arr,1,keys,block=22,reps=107):
            for k in ['diff','hi','lo']:np.testing.assert_equal(row[k],[0.,0.])

    def test_flat_holds_ten(self):
        db,top,low,both=sample()
        policy=methods(top,low,both)
        for test in ['std','strict']:
            x=run_one(db,policy['flat8'],(0,10),test)
            y=run_one(db,policy['reserve'],(0,10),test)
            self.assertEqual(len(x.trades),10)
            self.assertTrue(all(u.day==1 and u.cost<=8.e6 for u in x.trades))
            self.assertEqual(sum(u.day==1 for u in y.trades),8)

    def test_drawdown_direction_and_label(self):
        keys=list(methods(*sample()[1:]))
        returns=np.zeros((100,len(keys)))
        returns[0,keys.index('reserve')]=np.log(.90)
        returns[0,keys.index('flat8')]=np.log(.80)
        row=next(contrasts(returns,1,keys,block=60,reps=32))
        self.assertEqual((row['mode'],row['control']),('reserve','flat8'))
        np.testing.assert_allclose(row['diff'],[10.,10.])
