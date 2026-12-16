import unittest
import numpy as np
from .fast import play,Instruction
from .inception import sample,shrink


class Start(unittest.TestCase):
    def test_range(self):
        z=sample(0,14,5,[1,3,6,10,11,14])
        self.assertEqual(z['forward'].tolist(),[0,5])
        self.assertEqual(z['backward'].tolist(),[4,9])
        self.assertEqual(z['month'].tolist(),[1,3,6])
        self.assertEqual(z['daily'].tolist(),list(range(10)))

    def test_inflight(self):
        ans=Instruction(1,0,100.,.1,1.e6,95.,(90.,150.,125.))
        x=[(True,1,[ans]),(False,1,[]),(True,1,[])]
        r=play(x,0,capital=10000.,stop=1)
        self.assertEqual(r['nav'],[10000.,10000.,9950.])
        self.assertIsNone(r['win'])
        self.assertEqual(play(x,0,capital=10000.)['nav'][:3],r['nav'])
        with self.assertRaises(ValueError):play(x,0,stop=5)
        q=shrink([(True,2,[ans]),(False,1,[ans])],True)
        self.assertLess(q[0][2][0].liquidity,ans.liquidity)
        self.assertEqual(q[1][2][0],ans)
