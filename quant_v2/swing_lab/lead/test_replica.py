import unittest
import hashlib
import numpy as np
from unittest.mock import patch
from .archive2018 import verified
from .replica import omit, interaction, attribution, accounts, signals
from .test_signals import launch
from .test_tickets import fixture
from .signals import inverse,leadership,retests
from ..pullback.outcomes import play
from ..pullback.book import simulate


class History(unittest.TestCase):
    def test_source(self):
        body='종목코드,기업명,업종\n012345,회사,제조\n'.encode('utf8')
        sha=hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
        self.assertEqual(verified(body,sha,1),{'012345':('회사','제조')})
        with self.assertRaises(ValueError):
            verified(body+b' ',sha,1)
        with self.assertRaises(ValueError):
            verified(body,sha,2)

    def test_remove(self):
        y=np.array([2.,3.,-1.,1.])
        v=omit(y,np.array([0,0,1,2]))
        self.assertEqual((v['largest'],v['remove'],v['left']),(2,2,0.))

    def test_interaction(self):
        db,e,z=fixture()
        out=play(db,e)
        g=np.array([True])
        o=interaction(e,out,(0,129),[g,g,g,g])
        np.testing.assert_allclose(o['effects'],0.)
        np.testing.assert_allclose(o['n'],1.)

    def test_overlap(self):
        db,e,z=fixture()
        out=play(db,e)
        top=[[] for _ in range(db.days)]
        orders=[[] for _ in top]
        orders[18]=[0]
        top[18]=[e.ix[0]]
        for name,n in [('B',0),('last',0),('first',1),('dip',1)]:
            r,more=simulate(db,(0,129),top,e,orders,name,checks=out)
            self.assertEqual(more['pulls'],n)
            self.assertEqual(attribution(db,top,top,name,r,n,(0,129))['openGate'],n)

    def test_event_and_book(self):
        import datetime
        db=launch()
        db.dates=[(datetime.date(2023,1,1)+datetime.timedelta(i)).strftime('%Y%m%d')
                  for i in range(db.days)]
        tr=leadership(db)
        rev=inverse(db)
        pat=retests(db,tr,rev)
        ok=np.ones(db.n,bool)
        with patch('swing_lab.lead.replica.emit'),patch('swing_lab.lead.replica.prepare',
                return_value=[[] for _ in db.dates]):
            mask,outputs,terms=signals(db,tr,rev,pat,{'full':(0,349)},{'peers':(ok,ok)},np.ones(db.n))
            self.assertEqual(mask.sum(),1)
            accounts(db,pat,mask,outputs,terms,{'full':(0,349)})
