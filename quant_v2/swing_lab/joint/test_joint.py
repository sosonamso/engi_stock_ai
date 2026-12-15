import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ..rebuild import requested
from .accounts import effects
from .candidates import classify, selections, informative, daily_effect
from .placebo import shifted_rows, random_rows
from .rules import decide, policies


def example(t=0, trigger=(True, True), hot=(1,3), order=(0,9,4,5,3), tie=False):
    row = list(range(t*10, t*10+10))
    atr = np.full(10,.03)
    atr[list(hot)] = .05
    votes = np.full((2,10),.45)
    for k,ok in enumerate(trigger):
        if ok:
            votes[k,hot[k]] = .60
    ev = np.zeros(10)
    if not tie:
        ev[list(order)] = np.arange(5,0,-1)*.01
    return decide(row,atr,dict(mlp=votes[0],lstm=votes[1],ev=ev,
                               upside=ev,downside=np.zeros(10)))


class TestJoint(unittest.TestCase):
    def test_illustrative_tickets(self):
        d = example()
        self.assertEqual(d.state, 'both')
        self.assertFalse(d.same or d.independent or d.voted)
        self.assertEqual(d.mix,[0,9,4,5])
        self.assertEqual(d.refill,[0,9,4,5,2])
        info = classify(d)
        self.assertEqual(info['hotEdge'],[3])
        self.assertEqual(info['onlyEV'],[9,5])
        self.assertEqual(info['onlyB'],[1,2])
        self.assertEqual(info['matched'],[0,2,4,5])
        self.assertEqual(info['new'],[9])
        self.assertEqual(info['dropped'],[2])

    def test_switches_caps_and_no_retroactive_fill(self):
        days = [example(), example(1, (True, False)), None, example(3, (False, False))]
        s = policies(days)
        self.assertEqual(s['joint'].orders,[[0,9,4,5],[],[],[]])
        self.assertEqual(s['equalB'].orders[0],[0,2,4,5])
        self.assertEqual(s['jointB'].orders[0],[0,4,5,9])
        self.assertEqual(s['mlp'].orders[1],days[1].low)
        self.assertEqual(s['lstm'].orders[1],[])
        self.assertTrue(all(not p.orders[2] for p in s.values()))
        self.assertEqual([s['boost'].cap(i) for i in (0,1,10,30)],[.1,.05,.05,.05])
        self.assertEqual([s['trim'].cap(i) for i in (0,1,10,30)],[.1,.05,.1,.1])
        with self.assertRaises(ValueError):
            policies([days[0],days[0]])

    def test_state_and_maturity(self):
        days = [example(t) for t in range(45)]
        days[2] = example(2,hot=(0,9))
        days[3] = example(3,hot=(7,8))
        days[21] = None
        x = selections(days, 1, 43)
        self.assertFalse(x['both'][-1])
        self.assertEqual(x['both'].sum(),41)
        self.assertEqual(np.flatnonzero(x['isolated']).tolist(), [0,21,41])
        info = informative(days,1,x['both'])
        self.assertEqual(info['counts'],[1,39,1])
        self.assertEqual(info['kept'],164)
        self.assertEqual(info['needsHot'],41)
        self.assertEqual(info['mixDouble'],0)

    def test_ties_and_incomplete_forecast(self):
        x = example(tie=True)
        self.assertEqual(x.edge,list(range(5)))
        self.assertEqual(x.mix,[0,2,4])
        bad = np.zeros(10)
        bad[0]=np.nan
        with self.assertRaises(ValueError):
            decide(list(range(10)),np.ones(10),dict(mlp=bad))

    def test_names_and_timing_controls(self):
        days = [example(t,(True,t%4==0)) for t in range(80)]
        days[10] = None
        days[-1] = example(79)
        rng = np.random.default_rng(566)
        year = np.repeat([2023,2024],40)
        for sticky in (False,True):
            sampled = random_rows(days, np.tile(np.arange(10),80), rng, sticky)
            for d, row in zip(days, sampled):
                if d and d.m and d.l:
                    self.assertTrue(set(row) <= set(d.low))
                    self.assertEqual(len(set(row)),len(d.mix))
                else:
                    self.assertEqual(row,[])
            if sticky:
                self.assertEqual(sampled[0],[j-40 for j in sampled[4]])
        shift = shifted_rows(days, year, rng)
        self.assertFalse(shift[-1])
        self.assertEqual(sum(map(bool,shift[:40])),10)
        self.assertEqual(sum(map(bool,shift[40:])),10)
        self.assertTrue(all(not r or r==d.mix for r,d in zip(shift,days)))

    def test_daily_difference_has_one_vote_per_day(self):
        db = SimpleNamespace(net=np.array([.1,.2,-.1]))
        ts = [0,10,50,71,99,120]
        groups = {t:dict(a=[0] if t<60 else [0,1],b=[2]) for t in ts}
        out = daily_effect(db, ts, groups, 'a','b',0,125,200)
        self.assertEqual(out['n'],6)
        self.assertAlmostEqual(out['diff'],22.5)
        self.assertEqual(out['win'],100)
        self.assertEqual(out['deep'],-100)
        self.assertEqual(out['b60']['ci'].shape,(2,3))

    def test_bootstrap_pairs(self):
        r = np.full(350,.001)
        row = effects(np.column_stack([r,r,r*2]),1,['a','b','c'],[('a','b'),('a','c')],60,500)
        self.assertEqual(row[0]['simultaneous'],[0,0])
        self.assertAlmostEqual(row[1]['diff'],100*(np.exp(.35)-np.exp(.7)))
        self.assertLess(row[1]['simultaneous'][1],0)

    def test_manual_only(self):
        with tempfile.NamedTemporaryFile('w') as f:
            json.dump({'inputs':dict(study='control',horizon='true')},f)
            f.flush()
            with patch.dict(os.environ,GITHUB_EVENT_PATH=f.name,GITHUB_EVENT_NAME='workflow_dispatch'):
                self.assertTrue(requested('control'))
                self.assertFalse(requested('pairtime'))
                os.environ['GITHUB_EVENT_NAME']='schedule'
                self.assertFalse(requested('control'))
