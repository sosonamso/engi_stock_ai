import unittest
from unittest.mock import patch
import numpy as np
from .test_tickets import fixture, bar
from .test_paired import mock
from .counter import FIXED
from .explain import costlier
from .protect import ProtectiveLot, paths, mixed, stats, ledgers, NAMES
from ..pullback.book import instructions


class Giveback(unittest.TestCase):
    def test_activation_is_tomorrow_not_today(self):
        db,e,_=fixture()
        bar(db,19,100.,101.,109.,97.)
        bar(db,20,99.,96.,100.,95.)
        x,v,hit=paths(db,e,FIXED)
        self.assertTrue(x.hit[0] and hit[0])
        self.assertGreater(v[0,2],1.)
        self.assertLess(v[0,3],-1.)
        self.assertGreater(v[0,4],2.5)
        lot=ProtectiveLot(db,e.ix[0],19,db.tape[db.lut[19,0]],7,FIXED,'both')
        self.assertIsNone(lot.update(19))
        self.assertEqual(lot.left,4)
        saved=lot.proceeds
        self.assertEqual(lot.update(20).reason,'stop')
        self.assertTrue(lot.tripped and lot.proceeds>saved)

    def test_ambiguous_and_open(self):
        db,e,_=fixture()
        bar(db,19,100.,101.,111.,93.)
        f,z,g=paths(db,e,FIXED)
        self.assertFalse(f.hit[0] or g[0])
        np.testing.assert_allclose(z,z[0,0])
        bar(db,19,100.,102.,104.,99.)
        bar(db,20,110.,105.,116.,95.)
        f,z,g=paths(db,e,FIXED)
        self.assertTrue(f.hit[0] and not g[0])
        self.assertGreater(z[0,2],2.)
        self.assertAlmostEqual(z[0,2],z[0,4])

    def test_gap_can_erase_the_half_profit(self):
        db,e,_=fixture()
        bar(db,19,100.,105.,110.,99.)
        bar(db,20,80.,84.,90.,75.)
        r,z,s=paths(db,e,costlier(FIXED))
        self.assertTrue(r.hit[0] and s[0] and z[0,4]<0.)

    def test_partial_cash(self):
        db,e,_=fixture()
        bar(db,19,100.,104.,111.,99.)
        bar(db,20,99.,100.,101.,96.)
        sel=np.ones(len(e),bool)
        bids=instructions(db,e,sel,np.ones(len(e)))
        top=[[] for _ in db.dates]
        r,info=mixed(db,(0,129),top,e,bids,FIXED,'both')
        self.assertEqual(info['pulls'],1)
        self.assertEqual(info['split'],1)
        self.assertEqual(info['raised'],1)
        self.assertEqual(len(r.trades),1)
        self.assertGreater(r.nav[20],r.nav[-1])
        self.assertAlmostEqual(r.nav[-1]-r.nav[0],info['amount'])

    def test_joint_comparison(self):
        db,_,_,top,e=mock()
        sel={k:np.ones(len(e),bool) for k in NAMES}
        span=(0,129)
        with patch('swing_lab.lead.protect.emit') as log:
            stats(db,e,sel,span,'test','base',paths(db,e,FIXED))
            ledgers(db,e,sel['main'],np.ones(len(e)),dict(B=top,low=top), 'test',span,'base',FIXED)
            self.assertEqual(sum(x.args[0]=='ldProtect' for x in log.call_args_list),30)
