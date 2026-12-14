"""No network. Scalar reference implementation, delayed data and encrypted replay."""
import contextlib
import io
import json
from math import log,log1p,sqrt,prod
from pathlib import Path
import sqlite3
from statistics import mean,stdev,correlation,covariance,variance
import tempfile
import unittest

import numpy as np
import clean
import factors
import feature_store as fs
import master
import panel
import posting
from test_archive import Memory


def scalar(data,b):
    o,h,l,c,v,a,s = data.tolist()
    b=b.tolist()
    def ret(n):
        return c[-1]/c[-n-1]-1
    r=[c[j]/c[j-1]-1 for j in range(1,252)]
    r20,r60,b60=r[-20:],r[-60:],b[-60:]
    e=[]
    for i in range(60,80):
        z=r[-80:][i-60:i]
        x=b[i-60:i]
        beta=covariance(z,x)/variance(x)
        e.append(r[-80:][i]-mean(z)-beta*(b[i]-mean(x)))
    c20,c60=c[-20:],c[-60:]
    tr=[max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1])) for i in range(-20,0)]
    def width(k):
        return max(h[-k:])-min(l[-k:])
    clv=[(2*w-u-z)/(u-z) if u!=z else 0 for w,u,z in zip(c20,h[-20:],l[-20:])]
    v20=v[-20:]
    lv=[log1p(x) for x in v]
    return [
        *[ret(k) for k in (1,5,20,60,120)],c[-6]/c[-61]-1,
        ret(5)-(c[-6]/c[-11]-1),mean(x>0 for x in r20),max(r20),min(r20),
        *[ret(k)-prod(1+x for x in b[-k:])+1 for k in (5,20)],
        covariance(r60,b60)/variance(b60),sum(e),stdev(e),
        mean(x-y for x,y in zip(r60,b60) if y<0),mean(x-y for x,y in zip(r60,b60) if y>0),
        correlation(r60,b60),abs(c[-1]-c[-21])/sum(abs(c[i]-c[i-1]) for i in range(-20,0)),
        correlation(range(60),[log(x) for x in c60]),
        c[-1]/mean(c20)-1,c[-1]/mean(c60)-1,mean(c20)/mean(c60)-1,
        mean(c60)/mean(c[-70:-10])-1,c[-1]/max(h)-1,c[-1]/min(l)-1,
        c[-1]/max(h[-21:-1])-1,1-min(l[-60:])/max(h[-60:]),
        h[::-1][:60].index(max(h[-60:])),(c[-1]-min(l[-20:]))/width(20),
        stdev(r20),stdev(r[-5:])/stdev(r20),mean(tr[-14:])/c[-1],
        mean(tr[-5:])/mean(tr),width(5)/width(20),
        sqrt(mean(min(x,0)**2 for x in r20)),
        min(c60[j]/max(c60[:j+1])-1 for j in range(60)),
        o[-1]/c[-2]-1,c[-1]/o[-1]-1,clv[-1],
        v[-1]/mean(v[-21:-1]),mean(v[-5:])/mean(v[-25:-5]),
        mean(v20)/mean(v[-80:-20]),(lv[-1]-mean(lv[-61:-1]))/stdev(lv[-61:-1]),
        log1p(mean(a[-20:])),mean(s[-5:])/mean(s[-25:-5]),
        sum(((x>0)-(x<0))*y for x,y in zip(r20,v20))/sum(v20),
        sum(x*y for x,y in zip(clv,v20))/sum(v20),
        correlation(r20,[lv[j]-lv[j-1] for j in range(-20,0)]),
        mean(abs(x)*1e8/y for x,y in zip(r20,a[-20:]))
    ]


def bar(day,idx,market,ticker,price,eligible):
    return [day,market,ticker,'sample',price,price+10,price-10,price,1000000,
            price*1000000,1,1,'OK','COMMON_EST',price,'NORMAL','20240101',1,
            price,price+10,price-10,price,1000000,idx,price*1000000,eligible]


def fixture(day,i):
    buf,wr=clean.table(clean.COLUMNS)
    for m in factors.MARKETS:
        wr.writerow(bar(day,i,m,'000010',5000+(i%13)*10,int(i>=252)))
        wr.writerow(bar(day,i,m,'000020',10000+(i%19)*100,int(i>=252 and i%2==1)))
    return buf.getvalue().encode()


class Tests(unittest.TestCase):
    def test_all_fifty(self):
        rng=np.random.default_rng(113)
        x=rng.uniform(101,149,(8,7,252))
        x[:,1,:]+=50
        x[:,2,:]-=50
        x[:,1,-3]=x[:,1,-8]=211
        x[2,1,-1]=x[2,2,-1]=x[2,3,-1]
        b=rng.normal(0,.01,(8,80))
        actual=factors.compute(x,b)
        expected=[scalar(t,v) for t,v in zip(x,b)]
        self.assertEqual(len(set(factors.NAMES)),50)
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-11)
        self.assertEqual(actual[0,28],2)
        self.assertEqual(actual[2,39],0)

    def test_missing_and_zero(self):
        x=np.ones((1,7,252))
        b=np.ones((1,80))*.01
        out=factors.compute(x,b)[0]
        for i in (13,14,15,16,18,19,20,30,32,34,35,44,49):
            self.assertTrue(np.isnan(out[i-1]),i)
        self.assertEqual(out[39],0)
        self.assertEqual(out[28],0)
        b[0,-9:]=-.01
        self.assertTrue(np.isnan(factors.compute(x,b)[0,15]))
        b[0,-10:]=-.01
        self.assertAlmostEqual(factors.compute(x,b)[0,15],.01)
        b[0,-6]=np.nan
        out=factors.compute(x,b)[0]
        self.assertTrue(np.isfinite(out[10]) and np.isnan(out[11]))
        self.assertEqual(out[36],0)

    def test_prior_weights_and_checkpoint(self):
        days=posting.sessions_after('20240101','20261211')[-331:]
        engine=factors.Window()
        for idx,d in enumerate(days[:329],1):
            engine.push(d,fixture(d,idx))
        copy=factors.Window.restore(engine.snapshot())
        for i,d in enumerate(days[329:],330):
            out,cov,b=engine.push(d,fixture(d,i))
            self.assertEqual(factors.dump(out),factors.dump(copy.push(d,fixture(d,i))[0]))
            self.assertEqual(cov[0],[2,2] if i==330 else [1,1])
            r=(5000+(i%13)*10)/(5000+((i-1)%13)*10)-1
            r2=(10000+(i%19)*100)/(10000+((i-1)%19)*100)-1
            self.assertAlmostEqual(b[0],(r+r2)/2 if i==330 else r)
        with self.assertRaises(ValueError):
            engine.push(days[-1],fixture(days[-1],331))

    def test_access_without_new_session(self):
        store=Memory()
        meta=master.Metadata('test')
        meta.get=lambda day,m:{'000010':('sample','보통주','주권')}
        st=dict(day='20261211',disabled=['KOSPI','KOSDAQ'],recent=dict(KOSPI=1,KOSDAQ=1),
                active={'KOSPI/000010':1,'KOSDAQ/000010':1})
        with contextlib.redirect_stdout(io.StringIO()):
            panel.recheck_access(store,'test',st,meta,True)
        meta.disabled.update(factors.MARKETS)
        panel.recheck_access(store,'test',st,meta,False)
        self.assertFalse(meta.disabled)

    def test_replay_precision_and_identity(self):
        a=np.zeros(1,dtype=factors.DTYPE)
        a['values'][0,1]=np.nan
        orig=factors.dump(a)
        a['values'][0,0]=1e-15
        self.assertTrue(fs.same_result(orig,factors.dump(a)))
        a['values'][0,0]=1e-6
        self.assertFalse(fs.same_result(orig,factors.dump(a)))
        a['values'][0,0]=0
        a['ticker'][0]=b'000010'
        self.assertFalse(fs.same_result(orig,factors.dump(a)))
        a['ticker'][0]=b''
        a['values'][0,1]=0
        self.assertFalse(fs.same_result(orig,factors.dump(a)))

    def test_partition_and_database(self):
        days=posting.sessions_after('20240101','20261211')[-335:]
        groups={'2025Q4':days[:105],'2026Q4':days[105:]}
        store=Memory()
        key='fixture'
        for q in groups:
            store.write(q,key,{'test':b'test'})
        fingerprint=panel.chain(store,groups)[1]
        parent=''
        n=eligible=0
        def seal(label,sessions):
            nonlocal parent,n,eligible
            data={}
            for d in sessions:
                n+=1
                data[d+'.csv']=fixture(d,n)
                last=(2+2*(n%2)) if n>=252 else 0
                eligible+=last
            state=dict(schema=1,counts=dict(eligible=eligible,days=n),recent=dict(eligible=last),day=sessions[-1])
            parent=panel.seal_bundle(store,key,label,state,data,sessions,fingerprint,parent)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            for q,ds in groups.items():
                seal(panel.HIST+q,ds)
            self.assertEqual(fs.run(store,key,groups)['rows'],eligible)
            prior=len(store.data)
            for day in ('20261214','20261215'):
                seal(panel.DAILY+day,[day])
                self.assertEqual(fs.run(store,key,groups)['rows'],eligible)
            self.assertEqual(fs.run(store,key,groups)['rows'],eligible)
            self.assertEqual(len(store.data),prior+4)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'test.sqlite'
                self.assertEqual(fs.export(store,key,path,groups)['rows'],eligible)
                db=sqlite3.connect(path)
                self.assertEqual(db.execute('select count(*) from features').fetchone()[0],eligible)
                self.assertEqual(len(db.execute('pragma table_info(features)').fetchall()),53)
                self.assertIsNone(db.execute('select beta_60 from features order by date limit 1').fetchone()[0])
                db.close()
        self.assertNotIn(key,log.getvalue())
        self.assertNotIn('000010',log.getvalue())


if __name__=='__main__':
    unittest.main()
