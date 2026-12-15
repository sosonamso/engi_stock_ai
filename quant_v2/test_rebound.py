import unittest
import numpy as np
import rebound as r

class Rebound(unittest.TestCase):
    def test_execution(self):
        k=(0,b'A')
        def market(j,cl,seg=1):
            return ('202601'+str(10+j),{k:(seg,100,cl,max(cl,100),min(cl,100),100)},[],{'gap':[(k,0)]} if not j else {})
        bars=[market(j,c) for j,c in enumerate([180,105,119,83,80])]
        base,_=r.portfolio(bars,0,4)
        self.assertEqual(base[0],0)
        x,_=r.portfolio(bars,0,4,'gap',2)
        self.assertEqual(x[4],1);self.assertTrue(1.85<x[0]<1.90)
        bars[2]=market(2,119,2)
        x,_=r.portfolio(bars,0,4,'gap',2)
        self.assertEqual(x[8],1);self.assertTrue(x[0]<-2.5)
    def test_signal(self):
        u=r.Study();u.flow={}
        keys=[(0,b'A'),(0,b'B')]
        px={k:(1,100,100,102,98,100) for k in keys}
        x=np.ones((2,50))
        ref={'edges':[.5],'counts':{'0-1':(101,13)},'stats':{'0-0':[93]}}
        q=[('202601'+str(10+j),px,keys,x,None) for j in range(15)]
        for j in range(4):
            raw=np.array([1.,0.]) if j==1 else np.zeros(2)
            u.observe(q[j:],ref,raw,0,np.array([1,2]),np.where(raw>0,np.nan,93.))
        self.assertEqual(u.reason['pool']['sessions'],1)
        self.assertEqual(u.reason['pool']['bucketOnly'],1)
        self.assertEqual(len(u.events['gap']),1)
        self.assertAlmostEqual(u.events['gap'][0][1][0,3],-.33,places=2)
        self.assertEqual(u.stream[1][3]['gap'][0][0],keys[0])
        r.report('test',u.events['gap']*5,'demo')
if __name__=='__main__':unittest.main()
