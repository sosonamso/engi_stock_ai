import datetime as dt
import unittest
import numpy as np
from .test_nu_tape import mock
from .nushadow import timecheck,extend,compare_day,cut
from .nu_inputs import LAST,DAY,digest,ticket_book
from .nu_daily import assess


class ShadowTest(unittest.TestCase):
    def test_time_lock(self):
        midnight=dt.datetime(2026,12,17,tzinfo=dt.timezone.utc)
        self.assertFalse(timecheck(midnight-dt.timedelta(seconds=1)))
        with self.assertRaises(ValueError):timecheck(midnight)
        with self.assertRaises(ValueError):timecheck(midnight+dt.timedelta(hours=6,minutes=34))
        self.assertTrue(timecheck(midnight+dt.timedelta(hours=6,minutes=35)))
    def test_commits(self):
        db,m=mock()
        anchor=dict(date=LAST,entry=DAY,timely=True,allow=True,closes=10,offset=list(range(10)),
            symbols=['%06d'%j for j in range(15)],close=[10000]*15)
        subset,x=extend(db,anchor,np.eye(2))
        self.assertEqual(subset,digest(ticket_book(m[-1])))
        self.assertEqual(x['threshold'],cut(100))
        data={'%06d'%i:[0,1,10000,10200,9900,10000,10000,1]for i in range(15)}
        old=[a for a in assess(ticket_book(m[-1]),data)if a['size']==100]
        current=list(compare_day(x,data))
        self.assertEqual(len(current),20)
        for o,v in zip(old,[w for w in current if w['model']in ('B','NU')],strict=True):
            for j in ('model','entry','minute','mark','fill','verified','used','average'):
                self.assertEqual(o[j],v[j])
        del data['000009']
        self.assertTrue(all('mark'not in v for v in compare_day(x,data)))
        db.x[-15::2,44]=np.log1p(25.e9)
        a,b=extend(db,anchor,np.eye(2))
        self.assertNotEqual(a,subset)
        self.assertNotEqual(digest(b),digest(x))
        self.assertEqual(b['books']['B'][0][0],b['books']['lower'][0][0])
        self.assertNotEqual(b['books']['B'][1][0],b['books']['lower'][1][0])
