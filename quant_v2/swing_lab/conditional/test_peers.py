import unittest
import numpy as np
from types import SimpleNamespace as NS
from .peers import peers,binmean,seats
from .ledger import Source


class Peers(unittest.TestCase):
    def test_no_cross_board_or_date(self):
        d=NS(t=np.repeat([0,1],12),sid=np.tile(np.arange(12),2),x=np.zeros((24,50)),
             lut=np.arange(24).reshape(2,12),exchange_data=np.zeros((24,2)),sl=lambda t:slice(12*t,12*t+12))
        d.exchange_data[[0,2,13,15],1]=1
        d.x[:,0]=d.sid
        choose=np.zeros(24,bool)
        choose[[1,14]]=True
        a=peers(d,[[1,3],[14,12]],choose,2)
        np.testing.assert_equal(a,[[4,5],[16,17]])
        d.x[12:]+=1.e5
        np.testing.assert_equal(peers(d,[[1,3],[14,12]],choose,2)[0],a[0])
    def test_same_dates(self):
        v=np.array([1.,0.,-.20])
        t=np.array([0,0,2])
        r=binmean(t,v,np.ones(3,bool),4)
        self.assertTrue(np.isnan(r[1]))
        np.testing.assert_allclose(r[[0,2]],[.50,-.20])
        s=Source('B',[[0,1],[],[2]],np.arange(3))
        flag=np.array([False,True,False])
        self.assertEqual(seats(s,flag).queue,[[1],[],[]])
        self.assertEqual(seats(s,flag,True).queue,[[0,1],[],[]])
