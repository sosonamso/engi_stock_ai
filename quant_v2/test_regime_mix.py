import unittest
from regime_mix import account,portfolio,np

class Shared(unittest.TestCase):
    def test_budget(self):
        groups=[(i,.08) for i in range(12)]
        px={k:(1,100,100,100,100,100) for k,v in groups}
        rows=[('202501'+str(i+10),px,groups[:10] if not i else [],{'Vall':groups[10:] if not i else [],'Rall':groups if i else []} if i<3 else {}) for i in range(7)]
        a,base=account(rows,0,6)
        np.testing.assert_allclose(base,portfolio(rows,0,6)[1])
        # All capital slots consumed, no same-day replacement.
        v,y=account(rows,0,6,'all','all')
        self.assertEqual((v[3],v[8],v[11]),(10,0,2))
        np.testing.assert_allclose(y,account(rows,0,6,'off','all')[1])
        v,y=account(rows,0,6,'off','all',last=True)
        self.assertEqual(v[11],0)
        np.testing.assert_allclose(y,base)
    def test_dates(self):
        k=1
        rows=[('202501'+str(i+10),{k:(1,100,c,max(c,100),min(c,100),100)},[],{'Vall':[(k,0)],'Rall':[(k,0)]} if i==0 else {}) for i,c in enumerate([90,103,102,97,95,110,88])]
        v,y=account(rows,0,6,'all','all')
        self.assertEqual((v[3],v[8],v[11]),(1,0,1))
        self.assertTrue(9<v[12]<10)
        r,_=account(rows,0,6,'all')
        self.assertTrue(2<r[9]<3)
        np.testing.assert_allclose(account(rows,0,6,'all')[1],portfolio(rows,0,6,'Rall',1)[1])
if __name__=='__main__':unittest.main()
