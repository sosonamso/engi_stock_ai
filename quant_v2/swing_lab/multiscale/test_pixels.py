import unittest
import numpy as np
from .pixels import raster,pictures,patches,scramble,scatter,learn_image,Conv2
from .test_calendar import demo
from .bars import calendar,bars
from ..pullback.model import loss,scores


class ImageTests(unittest.TestCase):
    def test_raster(self):
        candles=np.array([[[60.,70.,80.,50.,500.,1.],[70.,65.,85.,55.,1200.,1.]]])
        img=raster(candles)
        self.assertEqual(img.shape,(1,40,2,2))
        self.assertEqual(img[0,0,1,0],1)
        self.assertEqual(img[0,31,0,0],1)
        self.assertGreater((img[0,32:,1,0]>0).sum(),(img[0,32:,0,0]>0).sum())
        np.testing.assert_array_equal(img[0,:,1,1],-img[0,:,1,0])
        self.assertTrue((img[0,:,0,1]==3).any())
        candles[:,:,:4]*=10
        candles[:,:,4]*=2
        np.testing.assert_array_equal(raster(candles),img)
        candles[0,0,2]=49
        with self.assertRaises(ValueError):raster(candles)

    def test_geometry(self):
        rng=np.random.default_rng(604)
        x=rng.normal(size=(4,10,12,8))
        for stride in (2,4):
            a=np.pad(x,((0,0),(1,1),(0,0),(0,0))) if stride==4 else x
            v=patches(a,stride)
            direct=np.stack([u[i:i+4,j:j+4].ravel() for u in a
                             for i in range(0,a.shape[1]-3,stride)
                             for j in range(0,a.shape[2]-3,stride)])
            np.testing.assert_array_equal(direct,v)
        y=patches(np.pad(x,((0,0),(1,1),(1,1),(0,0))),2)
        g=rng.normal(size=y.shape)
        self.assertAlmostEqual(np.sum(y*g),np.sum(x*scatter(g,x.shape)),places=8)

    def test_all_layers(self):
        rng=np.random.default_rng(934)
        seq=rng.normal(size=(3,24,16,2))
        x=rng.normal(size=(3,3))
        y=(rng.random((3,4))>.5)*1.
        net=Conv2(x.shape[1],seq.shape[1:],19,np.float64)
        logits,cache=net.forward(x,seq)
        grads=net.backward(cache,loss(logits,y)[1])
        step=1.e-6
        for w,dw in zip(net.params,grads):
            for j in range(3):
                v=rng.normal(size=w.shape)
                v/=np.linalg.norm(v)
                w+=step*v
                hi=loss(net.forward(x,seq)[0],y)[0]
                w-=2*step*v
                lo=loss(net.forward(x,seq)[0],y)[0]
                w+=step*v
                self.assertAlmostEqual((hi-lo)/(2*step),np.sum(v*dw),places=6)

    def test_signal_only(self):
        db=demo(d=520)
        c=calendar(db.dates)
        ii=np.flatnonzero((db.t<=415)&(db.t>=300))
        image=pictures(db,c,ii,'partial',40,chunk=23)
        altered=scramble(image)
        self.assertTrue((image!=altered).any())
        np.testing.assert_array_equal(image.sum(2),altered.sum(2))
        np.testing.assert_array_equal(altered,scramble(image))
        db.tape[db.t>415,1:]*=2
        np.testing.assert_array_equal(image,pictures(db,c,ii,'partial',40))
        x=np.zeros((len(image),1),'f4')
        y=(np.arange(len(x))%2==1).astype('f4')
        chart=image.copy()
        chart[y==1,:20]=0
        z=np.tile(y[:,None],(1,4))
        net=learn_image('image',x,chart,z,325,epochs=4,batch=64)
        p=scores(net,x,chart)
        self.assertGreater(p[y==1,0].mean()-p[y==0,0].mean(),.55)
        with self.assertRaises(ValueError):Conv2(0,(40,14,2),41)

class Recognition(unittest.TestCase):
    def test_auprc(self):
        from .recognize import average_precision,result
        y=np.array([1,0,1,0],bool)
        p=np.arange(4.,0.,-1.)
        self.assertAlmostEqual(average_precision(y,p),.5+.5*2/3)
        self.assertAlmostEqual(average_precision(y,np.ones(4)),.5)
        r=result(y,p/5,p>=3)
        self.assertEqual((r['precision'],r['recall'],r['found']),(50.,50.,1))
        self.assertIsNone(result(y,p/5,p<0)['precision'])

    def test_historical_only(self):
        from .recognize import balanced
        y=np.arange(8000)%20==0
        r=balanced(np.arange(4000),2020,y,3000)
        self.assertEqual(len(r),3000)
        self.assertEqual(y[r].mean(),.25)
        self.assertTrue((r<4000).all())
        y[4000:]=True
        np.testing.assert_array_equal(r,balanced(np.arange(4000),2020,y,3000))
        self.assertEqual(len(np.unique(r[~y[r]])),2250)

    def test_block(self):
        from .recognize import Blocks,BLOCKS
        from .test_calendar import sample
        from .walk import train,forecasts
        from unittest.mock import patch
        db=demo(2,2410)
        panel=Blocks(db)
        e=sample(db)
        y=np.column_stack([e.sid==k%2 for k in range(4)]).astype('f4')
        seq=pictures(db,calendar(db.dates),e.ix,'daily',40)
        on=np.ones(len(e),bool)
        with patch('swing_lab.multiscale.walk.emit') as log:
            r=train(panel,e,on,y,seq,'im',years=BLOCKS,kinds=('image',),seeds=(71,),
                    lag=0,epochs=1,learner=learn_image)
            self.assertEqual(len(log.call_args_list),3)
            for call,yr in zip(log.call_args_list,BLOCKS):
                self.assertTrue(call.kwargs['through']<yr*10000+101)
        f=forecasts(panel,e,on,y,dict(full=r),lag=0,years=BLOCKS)
        self.assertTrue(np.isfinite(f['full'].p[db.year[e.t]>=2019]).all())
        self.assertFalse(f['full'].pick[db.year[e.t]<=2020].any())
