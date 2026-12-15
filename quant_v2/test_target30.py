"""Synthetic price paths for event labels and the optional target field."""
import unittest
import numpy as np
from target30 import events,run

def bar(op=100,cl=100,hi=100,seg='a'):
    return (seg,op,cl,max(op,hi,cl),min(op,cl),op)

def path(changes):
    return [(f'202301{n+1:02}',{1:changes.get(n,bar())},[1],None,None) for n in range(21)]

class Target(unittest.TestCase):
    def label(self,changes):
        return events(path(changes),np.array([.08]))[0].tolist()

    def test_barriers(self):
        self.assertEqual(self.label({20:bar(115,129,130)})[:4],[1,1,1,0])
        self.assertEqual(self.label({1:bar(100,92),3:bar(115,130)})[:4],[1,1,0,0])
        self.assertEqual(self.label({2:bar(110,92,130)})[:4],[1,1,1,0])
        self.assertEqual(self.label({1:bar(110,111),2:bar(112,130)})[:4],[1,0,0,0])
        self.assertEqual(self.label({1:bar(129,130)})[0],0)

    def test_interruption(self):
        for x in [None,False,bar(seg='b')]:
            self.assertEqual(self.label({2:x,3:bar(120,130)})[:5],[1,0,0,0,0])
            self.assertEqual(self.label({2:bar(110,130),3:x})[:5],[1,1,1,0,0])

    def test_targets(self):
        def pnl(*tp):
            rows=[(d,p,[(1,.08,*tp)] if not i else [],{})
                  for i,(d,p,*_) in enumerate(path({2:bar(110,110,120),3:bar(110,130)}))]
            return run(rows,10)[0][0]
        self.assertEqual(pnl(),pnl(1.15))
        self.assertLess(pnl(),pnl(1.30))
        self.assertGreater(pnl(1.30),2.9)

if __name__=='__main__':unittest.main()
