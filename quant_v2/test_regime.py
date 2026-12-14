import unittest
import numpy as np
import regime_study as rg


class RegimeTests(unittest.TestCase):
    def test_edges(self):
        x=np.array([.39,.40,.401,.599,.60,.63])
        np.testing.assert_array_equal(rg.classify(x,60),[2,2,1,1,0,0])

    def test_switch_only_restricts_existing_gate(self):
        old=np.full((4,10),11,np.int32)
        new=np.full_like(old,22)
        cap=np.array([1.,0.,1.,1.])
        state=np.array([0,1,2,1])
        book,used=rg.switch({'B':old,'N':new},cap,state,'BNX')
        np.testing.assert_array_equal(used,[1.,0.,0.,1.])
        np.testing.assert_array_equal(book[:,0],[11,22,11,22])
        np.testing.assert_array_equal(cap,[1.,0.,1.,1.])
        with self.assertRaises(ValueError):
            rg.switch({'B':old,'N':new},cap,state,'BXY')

    def test_weights(self):
        r=np.array([-.5,0.,.5])
        z=np.array([.5,0.,-.5])
        np.testing.assert_array_equal(rg.mix_score(r,z,0),r)
        np.testing.assert_allclose(rg.mix_score(r,z,20),[ -.3,0.,.3 ])
        np.testing.assert_allclose(rg.mix_score(r,z,50),np.zeros(3))
        with self.assertRaises(ValueError):rg.mix_score(r,z,51)

    def test_year_cut(self):
        a=np.ones((4,10),np.int32)
        b=np.ones(4)
        dates=np.array([2024,2025,2025,2026])
        configs={'B':(a,b),'N':(a*2,b*0),'F10':(a*3,b)}
        plan,gate=rg.splice(configs,dates,{2025:'N',2026:'F10'})
        np.testing.assert_array_equal(plan[:,0],[1,2,2,3])
        np.testing.assert_array_equal(gate,[1.,0.,0.,1.])
        np.testing.assert_array_equal(configs['B'][0],np.ones_like(a))
