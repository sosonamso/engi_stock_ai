from unittest import TestCase
from unittest.mock import patch
import numpy as np
from .test_calendar import demo,sample
from .cup import Cups
from .contour import crop,simulated,effect
from .pixels import raster
from ..data import H,L,O,C
from ..pullback.outcomes import play


class Aligned(TestCase):
    def test_edges(self):
        db=demo(4,650)
        e=sample(db)
        g={'left':30+np.arange(len(e))%91+12,'right':np.full(len(e),12)}
        c=Cups(e,{},g)
        v=crop(db,c)
        past=db.tape[db.lut[e.t-g['left'],e.sid]]
        end=db.tape[db.lut[e.t-g['right'],e.sid]]
        np.testing.assert_array_equal(v[:,0,0],past[:,O])
        np.testing.assert_array_equal(v[:,-1,1],end[:,C])
        for i in range(200):
            u=db.tape[db.lut[e.t[i]-g['left'][i]:e.t[i]-11,e.sid[i]]]
            self.assertAlmostEqual(u[:,H].max(),v[i,:,2].max())
            self.assertAlmostEqual(u[:,L].min(),v[i,:,3].min())
        with patch('swing_lab.multiscale.contour.emit') as pr:
            effect(e,play(db,e),{'direction':e.sid%2==1},(260,600),'x')
            self.assertEqual(pr.call_count,2)

    def test_simulated(self):
        x,y=simulated(800,10)
        self.assertEqual(raster(x).shape,(800,40,64,2))
        self.assertGreater(y.sum(),360)
        np.testing.assert_array_equal(x,simulated(800,10)[0])
        # The broad-bottom class spends more of its path near the low.
        z=x[:,:,1]
        floor=(z<=z.min(1)[:,None]+.3*np.ptp(z,axis=1)[:,None]).mean(1)
        self.assertGreater(floor[y].mean()-floor[~y].mean(),.15)
