import unittest
import numpy as np
from .dual import Twin,learn
from ..pullback.model import loss,scores


class Interaction(unittest.TestCase):
    def test_finite_difference(self):
        rng=np.random.default_rng(317)
        for shape in ((2,12,5),(2,16,16,2)):
            net=Twin(2,shape,14,np.float64)
            x=rng.normal(size=(7,2))
            z=rng.normal(size=(7,*shape))
            y=rng.integers(2,size=(7,4))
            vals,cache=net.forward(x,z)
            grads=net.backward(cache,loss(vals,y)[1])
            self.assertEqual(len(grads),len(net.params))
            for a,g in zip(net.params,grads):
                pos=np.unravel_index(abs(g).argmax(),g.shape)
                self.assertGreater(abs(g[pos]),1.e-9)
                saved=a[pos]
                def at(v):
                    a[pos]=saved+v
                    return loss(net.forward(x,z)[0],y)[0]
                fd=(at(1.e-6)-at(-1.e-6))/2.e-6
                a[pos]=saved
                self.assertAlmostEqual(g[pos],fd,delta=1.e-7)

    def test_learn(self):
        rng=np.random.default_rng(403)
        x=np.zeros((800,1),'f4')
        z=rng.normal(scale=.05,size=(800,2,16,4)).astype('f4')
        y=rng.integers(2,size=(800,2))
        z+=y[:,:,None,None]*2.-1.
        target=np.tile((y[:,0]==y[:,1])[:,None],(1,4)).astype('f4')
        net=learn('twin',x[:600],z[:600],target[:600],530,epochs=6,batch=64)
        prob=scores(net,x[600:],z[600:])[:,0]
        self.assertGreater(((prob>.5)==target[600:,0]).mean(),.9)
        for m in range(2):
            v=z[600:].copy()
            v[:,m]*=-1.
            score=scores(net,x[600:],v)[:,0]
            self.assertGreater(((score>.5)!=(prob>.5)).mean(),.9)
