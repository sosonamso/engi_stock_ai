import unittest
import numpy as np

from ..data import O, C, H, L, RAW, VOL
from ..pullback.events import Events
from ..pullback.outcomes import play, HIT, STOP, TIME
from ..pullback.outcomes import PRIMARY
from dataclasses import replace
from ..pullback.book import instructions
from .test_risk import queue
from .tickets import Lines, Ticket, paths, CASES, BASE
from .trigger import book, paired


def fixture():
    db,_top,_ = queue()
    db.tape[:,O:L+1] = [100.,100.,101.,99.]
    db.tape[:,RAW] = 100.
    t = np.array([18])
    e=Events(db.lut[t,0],t,t*0,t*0.+104,t-5,t*0.+84,t)
    line=Lines(*[np.array([x]) for x in (102.,103.53,99.,101.)])
    return db,e,line


def bar(db,t,op,cl,hi,lo):
    db.tape[db.lut[t,0],O:RAW+1]=op,cl,hi,lo,op


class Orders(unittest.TestCase):
    def test_trigger_late_time(self):
        db,e,z=fixture()
        bar(db,21,100.,104.,105.,99.)
        b,info=paths(db,e,z,BASE,[True])
        self.assertEqual((info['entry'][0],b.end[0],b.reason[0]),(21,30,TIME))
        self.assertTrue(info['late'][0])
        self.assertFalse(paths(db,e,z,CASES['one'],[True])[0].fill[0])
        db.tape[db.lut[21,0],VOL]=1.e8
        self.assertAlmostEqual(paths(db,e,z,BASE,[True])[0].net[0],b.net[0])

    def test_ambiguous_low(self):
        db,e,z=fixture()
        bar(db,19,100.,108.,111.,97.)
        a,x=paths(db,e,z,BASE,[True])
        b,y=paths(db,e,z,CASES['reverse'],[True])
        self.assertTrue(x['unsure'][0] and a.tie[0])
        self.assertEqual((a.reason[0],b.reason[0]),(STOP,HIT))
        bar(db,19,102.,108.,111.,97.)
        self.assertEqual(paths(db,e,z,CASES['reverse'],[True])[0].reason[0],STOP)

    def test_gap_or_expired(self):
        db,e,z=fixture()
        self.assertEqual(paths(db,e,z,BASE,[True])[1]['reason'][0],'expired')
        bar(db,20,104,101,107,100)
        bar(db,21,100.,104.,105.,99.)
        self.assertEqual(paths(db,e,z,BASE,[True])[1]['reason'][0],'gap')
        bar(db,19,103,103,103,103)
        self.assertEqual(paths(db,e,z,BASE,[True])[1]['reason'][0],'locked')
        bar(db,19,98,94,99,94)
        self.assertEqual(paths(db,e,z,BASE,[True])[1]['reason'][0],'lost')

    def test_stops_and_failure(self):
        db,e,z=fixture()
        bar(db,19,102.,101.,103.,99.)
        bar(db,20,92.,93.,94.,91.)
        a,_=paths(db,e,z,CASES['failed'],[True])
        b,x=paths(db,e,z,CASES['structure'],[True])
        self.assertTrue(a.gap[0] and a.net[0]<-.09)
        self.assertAlmostEqual(x['risk'][0],1-99/102)
        self.assertEqual(b.reason[0],STOP)
        z.support[0]=54
        self.assertAlmostEqual(paths(db,e,z,CASES['two'],[True])[0].target[0],1.12)

    def test_match_day_order(self):
        db,e,z=fixture()
        # Existing one-session implementation independently resolves stop and target.
        z.price[0]=101*1.001
        z.cap[0]=103
        rs=np.random.default_rng(7959)
        for _ in range(60):
            for t in range(19,30):
                op,cl = rs.uniform(95.,105.,2)
                bar(db,t,op,cl,max(op,cl)+rs.uniform(0,7),min(op,cl)-rs.uniform(0,7))
            a,_=paths(db,e,z,CASES['one'],[True])
            b=play(db,e,replace(PRIMARY,order='trigger'))
            self.assertEqual((a.fill[0],a.end[0],a.reason[0]),(b.fill[0],b.end[0],b.reason[0]))
            if a.fill[0]:
                self.assertAlmostEqual(a.net[0],b.net[0])

    def test_cash(self):
        db,e,z=fixture()
        bar(db,22,102.,104.,112.,99.)
        row=instructions(db,e,[True],[.8])
        top=[[] for _ in range(db.days)]
        for t in (18,19,21):
            top[t]=db.lut[t,1:].tolist()
        for policy in CASES.values():
            out,info=paths(db,e,z,policy,[True])
            r,m=book(db,(0,129),top,e,z,row,policy,out,info)
            self.assertGreaterEqual(len(r.trades),9)
            self.assertEqual(m['checked'],int(out.fill[0]))
            self.assertAlmostEqual(r.nav[-1]-1.e8,sum(x.proceeds-x.cost for x in r.trades),places=4)
            self.assertGreaterEqual(r.nav.min(),0.)
        o=play(db,e)
        self.assertEqual(paired(e,np.array([True]),o,out,(0,129),14)['pairedOrders'],1)
