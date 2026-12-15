"""Offline parity checks. Uses only invented quotes, cash and model arrays."""
import datetime as dt
import unittest
from unittest.mock import patch

import numpy as np
import four as f
import four_models as m
import forward
import four_review


class Store:
    def __init__(self):
        self.assets = {}
        self.files = {}

    def read(self,label,key):
        return self.files.get(label,{})

    def write(self,label,key,data):
        assert label not in self.files
        self.files[label] = data
        name=label+'-123-'+'a'*64+'.es1'
        self.assets[name]=len(self.assets)+1

    def request(self,url):
        idx=int(url.rsplit('/',1)[1])-1
        name=list(self.assets)[idx]
        date=name.split('_')[1].split('-')[0]
        stamp=dt.datetime.strptime(f.b.next_open(date),'%Y%m%d').replace(hour=8,minute=59,second=59,tzinfo=f.b.collect.KST)
        return dict(name=name,state='uploaded',updated_at=stamp.isoformat())


def forecasts():
    return dict(mlp=[.60]+[.35]*9, lstm=[.59999]*10, upside=[.031+i*.001 for i in range(10)],
                downside=[.035]*10, ev=[(i-4)*.001 for i in range(10)],
                cutoff='20251230',model='a'*64)


def sample():
    codes = [f'{j:06d}' for j in range(10)]
    atr = [.07]+[.03]*7+[.065,.08]
    items = [dict(code=c, name='test'+c, market='KOSPI', segment='1', adjClose=1000.,
                  rank=j+1, stop=min(.12,2*atr[j])) for j,c in enumerate(codes)]
    sig = dict(date='20261215',entry='20261216',stamp='20261215180235',timely=True,
               allow=True,above=150,total=200,primary=items)
    px = {(0,c.encode()):('1',1000,1000,1050,940,1000) for c in codes}
    return codes, atr, sig, px


class TestFour(unittest.TestCase):
    def setUp(self):
        self.codes,self.atr,self.sig,self.px = sample()
        self.out = forecasts()
        self.now = dt.datetime(2026,12,16,8,59,59,tzinfo=f.b.collect.KST)

    def lock(self):
        return f.lock(self.sig,self.out,self.atr,self.now)

    def start(self):
        book = f.new()
        book.update(next=self.lock(),start='20261216')
        return book

    def test_decisions(self):
        sig = self.lock()
        self.assertEqual(sig['plans']['base'], self.codes)
        self.assertEqual(sig['high'], [self.codes[0],self.codes[9]])
        self.assertEqual(sig['plans']['trim'], self.codes)
        self.assertEqual(sig['plans']['mlp'], self.codes[1:9])
        self.assertEqual(sig['plans']['lstm'], [])
        self.assertEqual(sig['plans']['edge'], self.codes[::-1][:5])
        # The highest probability came from a discarded name.
        self.assertTrue(sig['timely'])
        self.out['upside'][0] = .4
        with self.assertRaises(ValueError): self.lock()

    def test_stable_ties(self):
        high,plans=f.choose(self.codes,[.07]*10,
                             dict(self.out,upside=[.035]*10,ev=[0.]*10),True)
        self.assertEqual(high,self.codes[-2:])
        self.assertEqual(plans['edge'],self.codes[:5])

    def test_no_backfill_or_wait_override(self):
        self.now += dt.timedelta(seconds=1)
        late = self.start()
        self.assertFalse(late['next']['timely'])
        self.assertFalse(any(late['next']['plans'].values()))
        self.assertFalse(late['next']['forecast'])
        f.settle(late,'20261216',self.px)
        self.assertEqual(late['missed'],1)
        self.assertEqual(late['accounts']['base']['cash'],forward.START)
        self.now -= dt.timedelta(seconds=2)
        self.sig.update(allow=False,above=20)
        wait = self.start()
        self.assertFalse(any(wait['next']['plans'].values()))
        f.settle(wait,'20261216',self.px)
        self.assertEqual(wait['history'][-1]['kind'],'wait')
        self.assertEqual(wait['missed'],0)

    def test_parity_sizing_and_stops(self):
        book = self.start()
        original = forward.account()
        forward.step(original,'20261216',self.px,book['next'],False)
        f.settle(book,'20261216',self.px)
        base,trim,mlp,lstm,edge = book['accounts'].values()
        self.assertEqual(original,{k:base[k] for k in original})
        self.assertEqual([a['bought'] for a in book['accounts'].values()],[10,10,8,0,5])
        self.assertGreater(trim['cash'],9_900_000)
        for i,l in enumerate(trim['lots']):
            self.assertLessEqual(l['cost'],5e6 if i in (0,9) else 1e7)
            self.assertGreater(l['cost'],4.99e6 if i in (0,9) else 9.99e6)
        # A hole in the archive cannot stop loss monitoring.
        px = {k:('1',1000,885,1060,860,1000) for k in self.px}
        f.settle(book,'20261217',px)
        self.assertEqual(sum(l['pending'] for l in base['lots']),7)
        px = {k:('1',840,1000,1200,810,840) for k in self.px}
        f.settle(book,'20261218',px)
        self.assertEqual(base['wins'],3)
        self.assertEqual(base['exits'],10)
        self.assertEqual(book['missed'],2)
        self.assertAlmostEqual(base['nav']-forward.START,base['realized'],places=5)
        self.assertEqual([v['why'] for v in book['history'][-1]['accounts']['base']['sell']].count('stop'),7)

    def test_gap_and_same_day(self):
        book = self.start()
        px = {k:('1',1000,1040,1150,900,1000) for k in self.px}
        px[(0,b'000000')] = ('1',1281,1300,1600,1100,1281)
        f.settle(book,'20261216',px)
        a = book['accounts']['base']
        self.assertEqual((a['wins'],a['exits'],a['bought'],len(a['lots'])),(9,9,9,0))
        self.assertEqual(book['history'][0]['accounts']['base']['skip'],[['000000','gap']])

    def test_update_lock_and_date_gap(self):
        store = Store()
        rows = [(('20261216',self.px),{}),(('20261217',self.px),{})]
        with (patch.object(f.b.collect,'today',return_value=self.now) as now,
              patch.object(f.b,'latest_frames',return_value=(rows,[],{})),
              patch.object(m,'forecast',return_value=(self.out,self.atr)) as infer):
            first=f.update(store,'key',self.sig)
            self.assertEqual(first,f.update(store,'key',self.sig))
            infer.assert_called_once()
            self.assertEqual(first['history'],[])
            with self.assertRaises(ValueError):
                f.update(store,'key',dict(self.sig,stamp='20261215180931'))
            now.return_value=self.now+dt.timedelta(days=2)
            new = dict(self.sig,date='20261217',entry='20261218',stamp='20261217183000')
            updated=f.update(store,'key',new)
            self.assertEqual((updated['days'],updated['missed']),(2,1))
            self.assertEqual(updated['accounts']['base']['bought'],10)
            with self.assertRaises(ValueError): f.update(store,'key',self.sig)
            store.assets['four1_20261217-124-'+'b'*64+'.es1']=1
            with self.assertRaises(ValueError): f.update(store,'key',new)

    def test_server_cutoff(self):
        store=Store()
        book=self.start()
        store.write('four1_'+self.sig['date'],'key',{})
        receipt=store.request('/releases/assets/1')
        receipt['updated_at']='2026-12-16T00:00:00+00:00'
        with patch.object(store,'request',return_value=receipt):
            self.assertEqual(f.receipt(store,book),'20261216090000')
        self.assertFalse(book['next']['timely'])
        self.assertFalse(any(book['next']['plans'].values()))
        self.assertFalse(book['next']['forecast'])
        f.settle(book,'20261216',self.px)
        self.assertEqual(book['accounts']['base']['bought'],0)
        self.assertEqual(book['missed'],1)

    def test_independent_reconciliation(self):
        book=self.start()
        four_review.reconcile(book)
        f.settle(book,'20261216',self.px)
        book['next']=dict(self.lock(),date='20261216')
        four_review.reconcile(book)
        book['accounts']['base']['cash']+=10.
        with self.assertRaises(ValueError):four_review.reconcile(book)
        with self.assertRaises(ValueError):four_review.Reader(Store()).write('label','test',{})

    def test_long_history_and_size(self):
        import gzip
        dates=f.b.posting.sessions_after('20260601','20261215')
        self.assertGreater(len(dates),100)
        book=f.new()
        book['start']=dates[1]
        first=self.lock()
        for j,(prev,day) in enumerate(zip(dates,dates[1:])):
            book['next']=dict(first,date=prev,entry=day,stamp=prev+'193000')
            quotes={k:('1',1000,1050,1160 if (j+i)%3==0 else 1060,940,1000)
                    for i,k in enumerate(self.px)}
            f.settle(book,day,quotes)
        book['next']=first
        four_review.reconcile(book)
        public=f.summary(book)
        self.assertEqual(len(public['history']),90)
        self.assertEqual(sum('sell' in row['accounts']['base'] for row in public['history']),15)
        self.assertGreater(public['accounts']['base']['exits'],100)
        self.assertLess(len(gzip.compress(f.b.encode(public))),forward.SIZE//2)

    def test_reference(self):
        x=np.zeros((150,50))
        old=dict(version='engistock.shadow.1',featureHash=f.hashlib.sha256(x.tobytes()).hexdigest(),
                 origin=dict(self.sig,top=self.codes),seeds=list(m.SEEDS),market=self.out,
                 ev=self.out['ev'],signals=dict(B=self.codes,mlp=self.codes[1:9],lstm=[],lstmEV=self.codes[::-1][:5]))
        m.check_reference(old,self.sig,x,self.out)
        f.lock(self.sig,self.out,self.atr,self.now,old)
        with self.assertRaises(ValueError):
            m.check_reference(old,self.sig,x,dict(self.out,lstm=[.601]*10))
        old['signals']['lstmEV'].reverse()
        with self.assertRaises(ValueError): f.lock(self.sig,self.out,self.atr,self.now,old)

    def test_frames(self):
        keys = list(self.px)
        x = np.ones((10,50))
        x[:,32]=self.atr
        x[:,44]=-np.arange(10)
        px = {k:p+(1000,1030,990,1000) for k,p in self.px.items()}
        rows = [(('20261215',px,keys,x,None),{})]*61
        signal = dict(self.sig,total=10,above=10)
        args = m.feature_rows(rows,np.zeros(250),signal)
        self.assertEqual([v.shape for v in args],[(10,53),(10,12,6),(10,55),(10,60,8),(10,)])
        np.testing.assert_equal(args[2][:,-1],np.arange(10)/9)
        np.testing.assert_equal(args[-1],self.atr)
        bad = dict(px)
        bad[keys[5]] = ('2',)+bad[keys[5]][1:]
        rows[0] = (('20260915',bad,keys,x,None),{})
        with self.assertRaises(ValueError):m.feature_rows(rows,np.zeros(250),signal)

    def test_training_round_trip(self):
        rng = np.random.default_rng(10)
        data,arrays = {},[]
        for k,size in [('x',(53,)), ('seq',(12,6)), ('b_x',(55,)), ('b_seq',(60,8))]:
            market = not k.startswith('b_')
            x = rng.normal(size=(30,*size)).astype('f4' if market else 'f8')
            x[...,1]=.15
            norm = m.network.standardize if market else m.shortlist.normalize
            np.testing.assert_equal(m.normalize(data,k,x,True),norm(x,x)[0])
            arrays.append(x)
        raw = [v[:10] for v in arrays]+[np.ones(10)]
        y = rng.normal(size=30)/20
        for kind in m.MODELS:
            edge=kind=='edge'
            v = [m.normalize(data,k,x) for k,x in zip(('x','seq','b_x','b_seq'),arrays)]
            m.train(kind,data,v[2 if edge else 0],y if edge else y.astype('f4'),
                    v[3] if edge else v[1] if kind=='lstm' else None)
        files=m.pack(data,{'year':2026})
        result=m.predict(data,raw)
        self.assertEqual(m.predict(m.restore(files,{'year':2026}),raw),result)
        f.choose(self.codes,self.atr,result,True)
        with self.assertRaises(ValueError):m.restore(files,{'year':2027})
        data['edge_184_0'][0,0]=np.nan
        with self.assertRaises(ValueError):m.restore(m.pack(data,{}),{})


if __name__=='__main__':
    unittest.main()
