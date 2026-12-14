import unittest
import numpy as np
from rotation_restore import group_id,amount
import rotation_study as s
from swing_data import industry

class Check(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(10)
        self.g=np.repeat(np.arange(10),6)
        self.x=self.rng.normal(size=(60,4))
        self.val=self.rng.uniform(.5,2,size=(60,2))
    def test_industry_fields(self):
        import industries
        raw='Code,Name,Sector,Industry\n'+''.join(f'{i:06d},company{i},division,industry{i%80}\n' for i in range(800))
        table=industries.parse_snapshot(raw.encode())
        self.assertEqual(table['000042'][1],'industry42')
        with self.assertRaises(ValueError):
            industries.parse_snapshot(raw.replace('Industry','Other').encode())
        with self.assertRaises(ValueError):
            industries.parse_snapshot(raw.replace('Sector,Industry','Industry,Sector').encode())
    def test_existing(self):
        keys=[(0,str(i).encode()) for i in range(60)]
        names=dict.fromkeys(keys,'A B')
        book={str(i):('AB',self.g[i]) for i in range(60)}
        book['0']=('ZZ',0)
        codes=group_id(keys,names,book,{'0':'x'})
        self.assertEqual(codes[0].tolist(),[-1,0])
        p,r,v=s.components(codes[:,0],self.x,self.x,self.val)
        np.testing.assert_allclose(p[:,2],industry(keys,names,book,self.x),equal_nan=True)
        np.testing.assert_allclose(r[1:],0.)
    def test_trade_value(self):
        d=[{'a':1,'b':5} for i in range(20)]+[{'a':2,'b':1} for i in range(5)]
        np.testing.assert_allclose(amount(d,['a','b']),[[2,1],[1,5]])
        with self.assertRaises(ValueError):amount(d[1:],['a'])
        del d[1]['a']
        self.assertTrue(np.isnan(amount(d,['a'])[0,1]))
    def test_subtraction(self):
        # Common shock to every member of an industry leaves the expected ranks.
        now=np.repeat(self.g[:,None],4,axis=1)*.1
        value=np.column_stack((self.g+1,np.ones(len(now))))
        p,r,v=s.components(self.g,now,-now,value)
        np.testing.assert_allclose(p[:,0],r[:,0])
        np.testing.assert_allclose(v,p[:,0])
        self.assertTrue((v[-6:]>0).all())
        self.g[:3]=-1
        a,_,b=s.components(self.g,now,now,value)
        self.assertTrue(np.isnan(a[:6]).all() and np.isnan(b[:6]).all())
    def test_no_own_value(self):
        now=np.zeros_like(self.x)
        value=np.ones((len(now),2))
        now[0]=10;value[0,0]=10
        p,r,v=s.components(self.g,now,now,value)
        self.assertAlmostEqual(p[0,0],p[-1,0])
        self.assertAlmostEqual(v[0],v[-1])
        self.assertGreater(v[1],v[0])
    def test_mix(self):
        p,r,v=s.components(self.g,self.x,-self.x,self.val)
        a=s.variants(p,r,v)
        np.testing.assert_allclose(a[:,s.ALL.index('PVR20')],(p[:,2]+r[:,2]+v)/3)
        self.assertLessEqual(abs(a).max(),.5)
        picks=s.picks(a,np.arange(60),np.arange(60))
        self.assertEqual(picks[0,:3].tolist(),[59,58,57])
        self.assertEqual(picks.shape,(len(s.ALL),10))
    def test_equal_blend(self):
        # Identical blended ranks use liquidity for no-industry orders.
        raw=np.ones(12)
        liq=np.arange(12)[::-1]
        core=np.arange(12)/11
        matrix=s.score_matrix('A',core,np.zeros((12,len(s.ALL))),raw)
        out=s.picks(matrix,np.arange(12),liq)
        self.assertEqual(out[0,0],0)
        self.assertEqual(out[s.ALL.index('P20'),0],11)
    def test_history_only(self):
        x=np.zeros((100,8,6))
        x[:,:,2]=np.arange(1,101)[:,None]
        side=np.zeros((8,7))
        side[:,4:]=[71/(71-d)-1 for d in [5,20,60]]
        args=(x,70,np.arange(8),side)
        a,b=s.prior(*args)
        self.assertAlmostEqual(a[0,1],71/61-1)
        self.assertAlmostEqual(b[0,3],66/6-1)
        x[71:,:,2]=9000
        np.testing.assert_allclose(s.prior(*args),(a,b))
    def test_select(self):
        a={k:{'cagr':0.,'dd':-.3} for k in s.MAIN}
        a['P5'].update(cagr=.5,dd=-.22)
        a['PVR60'].update(cagr=.15,dd=-.13)
        self.assertEqual(s.choose(a),('PVR60',1))
        a['PVR60']['dd']=-.26
        self.assertEqual(s.choose(a),('P5',0))
if __name__=='__main__':unittest.main()
