import unittest
import json
from unittest.mock import patch
import numpy as np
from ..ledger import original,simulate
from ..test_orders import stub,candle
from .market_index import (calendar,streams,positions,allocation,annual_cash,attribution,
                           factor,months,snapshot,rate,residual_bands)
from .marketedge import contrasts


class IndexCheck(unittest.TestCase):
    def test_order(self):
        db=stub(30,2)
        db.x[:,44]=np.log1p(1e10)
        db.stops=np.full(db.n,.08)
        db.exchange_data[db.lut[:,1],1]=1
        candle(db,2,10000,12000,9800,11900,0)
        q=original(db,[[0,1]]+[[] for t in range(29)])
        v=simulate(db,[q],(0,25))
        w,error=positions(db,v,[q])
        self.assertLess(error,.001)
        self.assertEqual(float(w[0].sum()),0)
        self.assertGreater(w[1].min(),0)
        self.assertEqual(float(w[2,0]),0)
        self.assertGreater(w[2,1],0)
        self.assertEqual(float(w[20].sum()),0)
        with self.assertRaises(ValueError):positions(db,v,[q,q])
        target=np.zeros_like(w[:-1])
        target[0]=.5
        target[1,0]=.25
        target[2,0]=.15
        fixed,c,twin=allocation(w[:-1],target)
        self.assertEqual(twin[0],0.)
        self.assertAlmostEqual(twin[1],w[1,0]/4.)
        self.assertEqual(twin[2],0.)
        self.assertGreater(c[2],0.)
        self.assertGreater(fixed[0],0.)

    def test_mix(self):
        p=np.array([[70.,320.],[140.,160.],[70.,320.]])
        z,r=streams(p)
        self.assertAlmostEqual(rate(z['mix'],1.),0.)
        self.assertAlmostEqual(rate(z['daily'],1.),56.25)
        self.assertAlmostEqual(rate(z['half'],1.),26.5625)
        with self.assertRaises(ValueError):streams(p*0.)
        with self.assertRaises(ValueError):allocation(np.full((2,2),.7),r)
        d=attribution(np.zeros(2),np.array([[0.,.5],[.5,0.]]),r,1)
        self.assertAlmostEqual(d['static']+d['vary']+d['rotate']+d['residual'],d['active'])
        self.assertAlmostEqual(d['twin'],-43.75)
        self.assertAlmostEqual(d['vary'],0.)

    def test_missing(self):
        with patch('pathlib.Path.read_text',return_value=json.dumps(dict(KOSPI=[],KOSDAQ=[]))):
            with self.assertRaisesRegex(ValueError,'alignment'):calendar(stub(10))

    def test_series(self):
        dates=['20230101','20230104','20230202','20240101']
        np.testing.assert_allclose(months(np.array([-.10,.10,.25]),dates),[.9,.99,1.2375])
        d=snapshot(np.array([-.25,.5,-.1]),1.)
        self.assertAlmostEqual(d['dd'],-25.)
        self.assertEqual(d['under'],2)
        self.assertAlmostEqual(rate(annual_cash(dates),365/365.25),2.)
        with self.assertRaises(ValueError):annual_cash(dates[::-1])
        with self.assertRaises(ValueError):snapshot(np.array([.5,-1]),1.)

    def test_linear(self):
        rng=np.random.default_rng(9)
        x=rng.normal(0,.01,size=(211,2))
        y=.0001+.4*x[:,0]+.2*x[:,1]
        a=factor(y,x,20,1.2)
        np.testing.assert_allclose([a['intercept'],a['market'],a['growth']],[2.11/1.2,.4,.2])
        y+=rng.normal(0,.005,size=len(y))
        z=factor(y,x,10,1)
        model=np.c_[np.ones(len(y)),x]
        e=y-model@np.linalg.lstsq(model,y,rcond=None)[0]
        bread=np.linalg.inv(model.T@model)
        kernel=np.maximum(0,1-np.abs(np.arange(len(y))[:,None]-np.arange(len(y)))/11)
        v=bread@model.T@(e[:,None]*e*kernel)@model@bread
        self.assertAlmostEqual(np.sqrt(v[0,0])*21100,z['se'])

    def test_blocks(self):
        n,reps,w=126,310,20
        x=np.random.default_rng(777).normal(0,.005,size=(n,4))
        r=list(residual_bands(x,1.,list('abcd'),[list('abcd')],w,reps))[0]
        start=np.random.default_rng(20261216+w+n).integers(0,n,(reps,(n+w-1)//w))
        ids=(start[:,:,None]+np.arange(w)).reshape(reps,-1)[:,:n]%n
        samples=np.expm1(x[ids].sum(1))@np.array([100,-100,-100,100])
        np.testing.assert_allclose(r['interval'],np.percentile(samples,[2.5,97.5]))
        self.assertEqual(len(contrasts(['B','standard'])[0]),11)
