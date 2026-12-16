import unittest
import numpy as np
from unittest.mock import patch
from ..data import H
from ..pullback.events import Events
from ..pullback.outcomes import play
from .counter import FIXED,refer,basket,difference,comparisons,unit
from .paired import selection,experiment,ledgers
from .test_risk import queue
from .signals import leadership


def mock():
    db,top,_=queue()
    db.year[:]=2024
    k=np.zeros(10,int)
    t=np.arange(5,105,10)
    ix=db.lut[t,k]
    peak=db.tape[ix,H]
    e=Events(ix,t,k,peak,t,peak,t-2)
    sector=np.tile(np.repeat([1.,2.],5),db.days)
    return db,leadership(db),sector,top,e


class Pairs(unittest.TestCase):
    def test_alignment(self):
        args=mock()
        db,tr,g,b,e=args
        ref,owner,mask=refer(*args)
        np.testing.assert_array_equal(mask.sum(0),[40,30,90,90])
        d=ref.ix.copy()
        db.tape[db.lut[e.t[-1]+1,0],H]=888
        again,who,group=refer(*args)
        np.testing.assert_array_equal(group,mask)
        np.testing.assert_array_equal(again.peak,ref.peak)
        np.testing.assert_array_equal(d,again.ix)
        vals=np.arange(len(ref))[:,None]+np.zeros((len(ref),3))
        v,n=basket(mask[:,0],vals,owner,len(e))
        self.assertEqual(v[0,0],2.5)
        self.assertEqual(n.max(),4.)
        selected=e.t>0
        with patch('swing_lab.lead.counter.emit'):
            comparisons(*args,{'core':selected},{'test':(0,129)})
        q=unit(play(db,e,FIXED))
        z=difference(e,(0,129),selected,q,q,n)
        np.testing.assert_allclose(z['diff'],0.)

    def test_signal_groups(self):
        db,_,_,top,e=mock()
        split=np.arange(len(e))%2==0
        u=play(db,e,FIXED)
        x=np.arange(len(e),dtype=float)/10
        f=selection(db,e,u,split,x,(0,129),250)
        self.assertEqual(f['n'],5)
        np.testing.assert_allclose(f['diff'][0],100*(u.net[split].mean()-u.net[~split].mean()))
        picks={'main':split,'core':e.t>0,'rest':~split}
        frames={'since':(0,129)}
        with patch('swing_lab.lead.paired.emit'):
            experiment(db,e,picks,{'main':x},frames)
            ledgers(db,e,picks,x,frames,top)
