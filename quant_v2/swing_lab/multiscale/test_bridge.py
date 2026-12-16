from unittest import TestCase
from unittest.mock import patch
import numpy as np
from . import bridge as b
from .test_calendar import demo
from .bars import sequence


class Bridge(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=db=demo(25,1965)
        db.allowed=np.arange(db.days)%2==0
        cls.top=[list(np.arange(i*25,i*25+10)[::-1]) if db.year[i]>=2020 else []
                 for i in range(db.days)]
        cls.u=b.cohort(db)

    def test_separation(self):
        u=self.u
        db=self.db
        p,i,j,e=b.extend(db,u,self.top)
        np.testing.assert_array_equal(e.ix,p.e.ix[j])
        np.testing.assert_array_equal(p.target[i],u.target)
        add=np.setdiff1d(j,i)
        self.assertGreater(len(add),5000)
        self.assertFalse(p.eligible[add].any())
        np.testing.assert_array_equal(p.target[p.eligible],u.target[u.eligible])
        subset=i[::16]
        np.testing.assert_array_equal(sequence(db,u.cal,p.e.ix[subset],'partial'),
                                      sequence(db,u.cal,p.e.ix[subset],'friday'))

    def test_neighbors(self):
        x=np.arange(50)
        a,z,d,g=b.match(np.stack([x,x],1),x,-x)
        np.testing.assert_array_equal(a,np.arange(10))
        np.testing.assert_array_equal(z,np.tile([10,11,12],(10,1)))
        self.assertAlmostEqual(d,6.5/50)
        self.assertAlmostEqual(g,d)
        with self.assertRaises(ValueError):b.match(x[:12,None],x[:12],x[:12])

    def test_matching(self):
        db=self.db
        u=self.u
        q={'one':u.e.ix,'two':-u.e.ix}
        with patch.object(b,'emit') as out:
            b.matched(db,u,q,'test',db.span(2021,2023))
        samples=[x.kwargs for x in out.call_args_list]
        all_days=[x for x in samples if x['gate']=='all' and x['group']=='all']
        for x in all_days:
            self.assertAlmostEqual(x['net']-x['peer'],x['gap'])
            self.assertGreater(x['dates'],120)
            parts=[s for s in samples if s['mode']==x['mode'] and s['group']=='all'
                   and s['gate']!='all']
            self.assertEqual(sum(s['dates'] for s in parts),x['dates'])
            self.assertAlmostEqual(sum(s['dates']*s['gap'] for s in parts)/x['dates'],x['gap'])

    def test_replay(self):
        db=self.db
        plan={'B':self.top,'day':self.top,'low':self.top}
        with patch.object(b,'emit') as out:
            for mode in ('daily','last_active','all_free'):
                b.books(db,plan,'test',db.span(2021,2023),mode)
        check=[x.kwargs for x in out.call_args_list if x.args[0]=='mxBridgeCI']
        self.assertTrue(len(check)>5)
        for rec in check:self.assertEqual(rec['diff'],0)
