import numpy as np
import m_shape_lab as lab

def run():
    rng=np.random.default_rng(11)
    v=np.ones((240,8))
    v[:,5]=np.arange(240)+100
    dates=lab.START+np.arange(240)
    i,x,f,a,b,_=lab.make(v,dates)
    assert i[0]==60 and np.isclose(a[0],20/160) and np.isclose(b[0],60/160)
    v[61:,5]*=2
    q=lab.make(v,dates)
    assert np.allclose(q[1][0],x[0]) and np.allclose(q[2][0],f[0])
    v[85:,0]=3
    q=lab.make(v,dates)
    assert np.isnan(q[4][0]) and np.isfinite(q[3][0])
    assert list(lab.spaced([0,1,2,3],[1,1,1,2],[0,60,61,61]))==[0,2,3]
    z=rng.normal(size=(300,12))
    assert np.allclose(lab.fit(z),lab.fit(z))
    ids=np.array([1,1,2,1])
    feats=np.zeros((4,10));feats[1,6]=1
    pairs=lab.match(np.array([0]),np.array([1,2,3]),ids,np.ones((4,12)),feats)
    assert pairs.tolist()==[[0,3]]

if __name__=='__main__':
    run()
