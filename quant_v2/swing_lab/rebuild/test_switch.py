import unittest
import numpy as np
from ..test_account import fixture,bar
from .switch import switch,conditions,Plan
from .book import replay


class TestSwitch(unittest.TestCase):
    def test_nonoverlap_and_exit_by_origin(self):
        db=fixture({2:bar(100,100),3:bar(95,100)})
        db.days=23
        db.n=23
        rows=[[t] for t in range(23)]
        a=np.full(23,.3)
        a[0]=.6
        a[1]=.35
        s=np.full(23,.35)
        s[0]=.6
        st=dict(fast=a,slow=s,delta=np.r_[0,np.diff(a)],low=np.zeros(23))
        normal=switch(db,dict(B=rows,H3=rows),Plan(),st=st)
        self.assertEqual(replay(db,normal,(0,22)).trades[0].reason,'reduce')
        st['slow'][0]=.4
        st['delta'][0]=.02
        cold,hot=conditions(st)
        self.assertTrue(cold[0] and not hot[0])
        alt=switch(db,dict(B=rows,H3=rows),Plan(),st=st)
        self.assertEqual(replay(db,alt,(0,22)).trades[0].reason,'time')
        variant=switch(db,dict(B=rows,H3=rows),Plan(defense='lost'),st=st)
        trade=replay(db,variant,(0,22)).trades[0]
        self.assertEqual((trade.reason,trade.end),('reduce',3))

    def test_weak_only_and_boundary(self):
        a=np.array([.55,.51,.6,.3])
        b=np.array([.45,.42,.4,.42])
        v,u=conditions(dict(fast=a,slow=b,delta=np.array([.1,-.04,.09,.07])))
        np.testing.assert_array_equal(v,[False,False,True,True])
        np.testing.assert_array_equal(u,[True,True,False,False])

    def test_complete_transition_assembly(self):
        from . import transition
        from .test_specialist import sample
        from .common import states
        from ..data import Panel
        from datetime import date,timedelta
        from unittest.mock import patch
        db=sample()
        db.top=Panel.top.__get__(db)
        db.allowed=db.breadth[:,0]>=.5
        db.dates=[(date(2015,1,1)+timedelta(days=t)).strftime('%Y%m%d') for t in range(db.days)]
        seen=[]
        def collect(panel,label,options):
            self.assertTrue(options)
            seen.append(label)
            for choice in options.values():
                self.assertEqual(len(choice.orders),panel.days)
            result=replay(db,next(iter(options.values())),(130,213))
            self.assertTrue(np.isfinite(result.nav).all())
        scores={key:db.z[:,i] for i,key in enumerate(['B','H3'])}
        extra={key:db.z[:,i+2] for i,key in enumerate(['P','S','E','PH'])}
        with patch.object(transition,'alt_scores',return_value=extra),patch.object(transition,'development',collect):
            transition.extended(db,scores,states(db))
        self.assertEqual(seen[-4:],['reaction_P','reaction_S','reaction_E','reaction_PH'])
