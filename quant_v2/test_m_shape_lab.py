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

def test_manage():
    v=np.full((110,8),100.)
    v[:,3]=110
    v[:,4]=90
    v[65,2]=95
    assert lab.manage(v)==(95.,0.,0)
    v[60,3]=131
    v[61,5]=90
    v[62,2]=85
    assert lab.manage(v)==(85.,130.,0)

if __name__=='__main__':
    test_manage()

def test_reader():
    import os,sys,tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    fields=['d']*26
    def stream(store,key,reader):
        for d in ['20140101','20261209','20261211','20261214']:
            v=[d,'KOSDAQ','123456','test',*['1']*8,'OK','COMMON','0','0',d,'1',*['1']*8]
            yield reader(d,(','.join(fields)+chr(10)+",".join(v)).encode(),None)
    mods={'clean':SimpleNamespace(COLUMNS=fields,COMMON=['COMMON']),
          'vault':SimpleNamespace(Draft=object),'rank_ic':SimpleNamespace(stream=stream)}
    cwd=os.getcwd()
    with tempfile.TemporaryDirectory() as path,patch.dict(sys.modules,mods),patch.dict(os.environ,KRX_TOKEN='fixture'):
        try:
            os.chdir(path)
            lab.extract()
            assert np.load('shape-bars.npy').shape==(1,2,8)
            assert np.load('shape-index.npz')['dates'].tolist()==[20261209,20261211]
        finally:
            os.chdir(cwd)

if __name__=='__main__':
    test_reader()
