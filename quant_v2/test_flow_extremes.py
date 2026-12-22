import numpy as np
from flow_extremes import samples,summarize
n=81;m=20
z=dict(codes=np.arange(m),dates=['2024%04d'%i for i in range(n)],sid=np.tile(np.arange(m),n),ptr=np.arange(n+1)*m)
a=np.full((n,m,3),[100,1,-2.])
a[60:,:,1]=99999
b=np.ones((n,m,6))
b[80,:11,2]=1.5
b[60,15,0]=2
a[0,16,0]=np.nan
x=samples(z,b,a)
assert len(x)==1 and len(x[0][1])==18
assert (x[0][2][:,5]==-1).all() and (x[0][2][:,14]==-1).all()
assert sum(x[0][2][:,0]>=.5)==11
summarize(x)
from flow_extremes import load_flow
import tempfile
with tempfile.NamedTemporaryFile(mode='w') as f:
    f.write('001111,20231212,100,-10,5,1\n')
    f.flush()
    r=load_flow(f.name,['001111'],['20231212'])
    assert list(r[0,0])==[100,-10,5]
