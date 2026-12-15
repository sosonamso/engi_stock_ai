import json
from datetime import date,timedelta
from unittest.mock import patch
import os
import unittest
import tempfile
from pathlib import Path
import numpy as np
from ..data import Panel
from . import requested
from .test_specialist import sample
from .frozen import eligibility,primary,portfolios,REFERENCE
from .book import TESTS,replay
from .settlement import reconcile
from .selection_audit import diagnostic


def mock_panel():
    db=sample()
    db.top=Panel.top.__get__(db)
    db.x[:,44]=np.log1p(3.e9)
    db.allowed=db.breadth[:,0]>=.5
    db.dates=[(date(2015,1,1)+timedelta(days=t)).strftime('%Y%m%d') for t in range(db.days)]
    scores={key:db.z[:,i] for i,key in enumerate(['B','H3','P','D','C','J'])}
    return db,scores


class TestFrozen(unittest.TestCase):
    def test_rebuild_requires_explicit_manual_switch(self):
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'event'
            with patch.dict(os.environ,GITHUB_EVENT_NAME='workflow_dispatch',GITHUB_EVENT_PATH=str(file)):
                for v in ['false',False,None,True,'true']:
                    file.write_text(json.dumps(dict(inputs=dict(study='audit',horizon=v))))
                    self.assertEqual(requested('audit'),v in (True,'true'))
                    self.assertFalse(requested('net'))
                with patch.dict(os.environ,GITHUB_EVENT_NAME='schedule'):
                    self.assertFalse(requested('audit'))

    def test_boundary(self):
        s=dict(fast=np.array([.5,.56,.49,.5,.51,.49]),
               slow=np.array([.65,.45,.66,.651,.44,.44]),
               delta=np.array([.04,.04,-.04,-.04,0,.01]))
        v,b=eligibility(s)
        np.testing.assert_array_equal(v,[False,False,False,False,False,True])
        np.testing.assert_array_equal(b,[False,False,False,True,False,False])

    def test_exhaustive_reconstruction_and_parity(self):
        db,scores=mock_panel()
        st,ls,books=portfolios(db,scores)
        self.assertEqual(list(books),list(REFERENCE))
        short=portfolios(db,{k:scores[k] for k in ('B','H3','P')},full=False)[2]
        weak,broad=eligibility(st)
        for k in short:
            self.assertEqual(books[k].orders,short[k].orders)
        for k in books:
            self.assertEqual(len(books[k].orders),db.days)
            self.assertGreater(len(replay(db,books[k],(120,239)).trades),5)
        for option in [dict(low=.40),dict(low=.50),dict(high=1.),dict(high=.6),dict(life=12)]:
            p=primary(db,ls,st,**option)
            self.assertEqual(len(p.orders),db.days)
        # Exercise a price break and make sure the verifier catches changes.
        r=replay(db,books['HP'],(120,239))
        selected=min(r.trades,key=lambda x:x.day)
        db.tape[db.lut[selected.day+1,db.sid[selected.ix]],0]=9
        for mode in ['HP','B']:
            for test in ['std','strict','hard']:
                r=replay(db,books[mode],(120,239),TESTS[test])
                scheme=weak if mode=='HP' else None
                check=reconcile(db,r,TESTS[test],scheme)
                self.assertLess(check['gap'],.001)
                r.trades[0].proceeds+=.01
                with self.assertRaises(AssertionError):
                    reconcile(db,r,TESTS[test],scheme)

    def test_family_adjustment(self):
        v=dict(a=np.ones(8),b=2*np.ones(8),c=np.arange(8),d=np.arange(8))
        d=diagnostic(v,'a')
        self.assertEqual(d['unique'],3)
        self.assertEqual(d['results']['b']['marginal'],2/256)
        self.assertGreaterEqual(d['results']['c']['family'],d['results']['c']['marginal'])
