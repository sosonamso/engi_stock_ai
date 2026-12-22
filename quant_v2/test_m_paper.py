"""Offline regressions for the parallel M and B comparison. Invented bars only."""
import copy
import datetime as dt
import unittest
from unittest.mock import patch

import chart_data
import forward
import m_paper as m


def bar(o=10000, c=10000, h=None, lo=None, segment='a', divisor=2):
    h = max(o, c) if h is None else h
    lo = min(o, c) if lo is None else lo
    return (segment, o/divisor, c/divisor, h/divisor, lo/divisor,
            o, h, lo, c, 100000, 0)


class Store:
    def __init__(self):
        self.assets, self.files = {}, {}
        self.late = False

    def write(self, label, key, data):
        assert label not in self.files
        self.files[label] = data
        self.assets[label + '-123-' + 'a'*64 + '.es1'] = len(self.assets)+1

    def read(self, label, key):
        return self.files[label]

    def request(self, url):
        name = list(self.assets)[int(url.split('/')[-1])-1]
        day = name.split('_')[1].split('-')[0]
        stamp = dt.datetime.strptime(m.b.next_open(day), '%Y%m%d').replace(
            hour=9 if self.late else 8, tzinfo=m.b.collect.KST)
        return dict(updated_at=stamp.isoformat(), state='uploaded', name=name)


class Paper(unittest.TestCase):
    def setUp(self):
        self.days = m.b.posting.sessions_after('20260401', '20261221')
        self.d = self.days[60:]
        self.items = [dict(code='%06d' % i, name='demo'+str(i), market='KOSPI',
                           segment='a', adjClose=5000., close=10000, stop=.08)
                      for i in range(11)]
        self.keys = list(map(forward.identity, self.items))
        self.px = {k:bar() for k in self.keys}
        self.frames = [((d, self.px.copy(), self.keys, None, None), {}) for d in self.days]
        self.store = Store()

    def signal(self, i=0):
        day = self.d[i]
        return dict(date=day, entry=self.d[i+1], stamp=day+'185900', timely=True, allow=True,
                    above=6, total=11, primary=copy.deepcopy(self.items[:10]))

    def clock(self, i=0):
        return dt.datetime.strptime(self.d[i], '%Y%m%d').replace(hour=19,tzinfo=m.b.collect.KST)

    def lock(self, candidates=None, i=0, sig=None):
        if candidates is None:
            candidates = [self.items[0]]
        return m.lock(sig or self.signal(i), dict(date=self.d[i],items=candidates),
                      self.frames[:61+i], self.clock(i))

    def start(self, candidates=None):
        return dict(m.new(), next=self.lock(candidates))

    def tick(self, book, i, quote=None):
        px = self.px.copy()
        if quote is not None:
            px[self.keys[0]] = quote
        m.settle(book, self.d[i], px)
        return book['history'][-1]

    def save(self, i=0, sig=None, scan=None):
        sig = sig or self.signal(i)
        with patch.object(m.b.collect,'today',return_value=self.clock(i)):
            return m.update(self.store, '', sig, self.frames[:61+i],
                            scan or (lambda:dict(date=self.d[i],items=self.items[:1])))

    def test_b_parity_price_and_chart(self):
        sig = self.signal()
        before = copy.deepcopy(sig)
        book = dict(m.new(), next=self.lock(sig=sig))
        days = {f[0]:{} for f,_ in self.frames[:61]}
        previous, visible = chart_data.series(self.frames[:61], self.keys[0], days, days, days,
                                               {d:1 for d in days})
        self.assertEqual(book['next']['seed']['000000']['closes'],
                         [p[3] for p in visible[-59:]])
        self.assertEqual(book['next']['items'][0]['close'],visible[-1][3])
        baseline = forward.account()
        for i in (1,2):
            px = self.px.copy()
            px[self.keys[0]] = bar(c=11500,h=11900) if i==1 else bar()
            forward.step(baseline,self.d[i],px,sig if i==1 else None,False)
            m.settle(book,self.d[i],px)
            self.assertEqual({k:book['base'][k] for k in baseline},baseline)
        self.assertEqual(sig,before)
        self.assertEqual(book['base']['bought'],10)
        self.assertEqual(book['account']['bought'],1)
        sig['primary'][0]['close'] += 1
        with self.assertRaises(ValueError):
            self.lock(sig=sig)
        with self.assertRaises(ValueError):
            self.lock([dict(self.items[0], adjClose=4999)])

    def test_ranked_signal_and_open(self):
        import numpy as np
        from test_m_candidates import fixture, bar as candle
        from m_candidates import scan
        frames = fixture(10)
        d = frames[-1][0][0]
        dates = [d, m.b.next_open(d)]
        output = []
        for index,day in enumerate(dates):
            if index:
                (old, _, keys, _, _), names = frames[-1]
                frames.append(((day, {k:candle(21000) for k in keys}, keys, None, None), names))
            for pos in (-2,-1):
                (session, px, keys, _, _), names = frames[pos]
                x = np.ones((len(keys),50))
                frames[pos] = ((session,px,keys,x,None),names)
            close = frames[-1][0][1][keys[0]][8]
            codes = [k[1].decode() for k in keys]
            obj = dict(latest=dict(date=day, entry=m.b.next_open(day), timely=True, above=10,
                                   total=10, allow=True, stocks=[dict(code=c) for c in codes]),
                       dates=[frames[-2][0][0],day],
                       stocks={c:[close,[j+1,[50],.08],None,[]] for j,c in enumerate(codes)})
            clock = dt.datetime.strptime(day,'%Y%m%d').replace(hour=19,tzinfo=m.b.collect.KST)
            sig = forward.signal(obj,frames[-1][0],names,frames[-2][0],clock)
            with patch.object(m.b.collect,'today',return_value=clock):
                output.append(m.update(self.store,'',sig,frames,lambda:scan(frames)))
        prior, following = output
        self.assertTrue(prior['next']['timely'])
        self.assertEqual(prior['start'],dates[1])
        self.assertEqual(prior['account']['bought'],0)
        self.assertEqual(following['account']['bought'],10)
        self.assertEqual(following['base']['bought'],10)
        self.assertEqual([i['code'] for i in prior['next']['items']],
                         [i[0] for i in following['history'][0]['buy']])
        self.assertTrue(all(l['date']==dates[1] and l['opening']==21000
                            for l in following['account']['lots']))

    def test_partial_sma_gap_and_cost(self):
        book = self.start()
        first = self.tick(book,1,bar(c=13100))
        acc = book['account']
        lot = acc['lots'][0]
        self.assertEqual((lot['initial'],lot['qty'],lot['touch']),(999,500,1))
        self.assertEqual(first['sell'][0]['qty'],499)
        self.assertEqual(first['sell'][0]['price'],13000)
        self.assertEqual(acc['exits'],0)
        self.tick(book,2,bar(12600,9500))
        self.assertEqual(lot['pending'],'sma60')
        self.assertFalse(self.tick(book,3,bar(6600,6600))['sell'])
        last = self.tick(book,4,bar(7050,8500))
        self.assertEqual(last['sell'][0]['why'],'sma60')
        self.assertEqual(last['sell'][0]['price'],7050)
        self.assertEqual((acc['exits'],acc['targets'],len(acc['lots'])),(1,1,0))
        proceeds = (13000*499 + 7050*500)*(1-forward.SLIP)*(1-forward.FEE-forward.tax(self.d[4]))
        cost = 10000*999*(1+forward.SLIP)*(1+forward.FEE)
        self.assertAlmostEqual(acc['realized'],proceeds-cost,places=6)
        self.assertAlmostEqual(acc['cash']-forward.START,proceeds-cost,places=6)
        self.assertAlmostEqual(acc['net'],proceeds/cost-1)

    def test_early_and_stop_priority(self):
        book = self.start()
        for i in range(1,6):
            self.tick(book,i)
        self.assertEqual(book['account']['lots'][0]['pending'],'early')
        row = self.tick(book,6,bar(10500,13000))
        self.assertEqual(row['sell'][0]['why'],'early')
        self.assertEqual(row['sell'][0]['price'],10500)
        book = self.start()
        self.tick(book,1,bar(c=9000))
        self.assertEqual(self.tick(book,2,bar(o=8200))['sell'][0]['why'],'stop')

    def test_touch_below60_same_day_and_gap_above_target(self):
        book = self.start()
        self.tick(book,1,bar(c=9500,h=13000))
        self.assertEqual(book['account']['lots'][0]['pending'],'sma60')
        self.assertEqual(self.tick(book,2)['sell'][0]['qty'],500)
        book = self.start()
        self.tick(book,1,bar(c=11000))
        row = self.tick(book,2,bar(13400,13300))
        self.assertEqual(row['sell'][0]['price'],13400)

    def test_deadline_and_runner_no_expiry(self):
        for touch in (True,False):
            book = self.start()
            for i in range(1,20):
                self.tick(book,i,bar(c=11000))
            row = self.tick(book,20,bar(c=13000 if touch else 11500))
            self.assertEqual(row['sell'][0]['why'],'target' if touch else 'time')
            for i in range(21,66):
                self.tick(book,i,bar(13000,13000))
            self.assertEqual(len(book['account']['lots']),int(touch))
            self.assertEqual(len(book['history']),45)
            if touch:
                self.assertEqual(book['account']['lots'][0]['age'],65)

    def test_new_entries_before_exits_no_same_day_reuse(self):
        book = self.start(self.items[:10])
        m.settle(book,self.d[1],{k:bar(c=9000) for k in self.keys})
        self.assertEqual(len(book['account']['lots']),10)
        self.assertTrue(all(l['cost'] <= .1*forward.START for l in book['account']['lots']))
        book['next'] = self.lock([self.items[0],self.items[10]],1)
        row = self.tick(book,2)
        self.assertEqual([reason for _,reason in row['skip']],['held','full'])
        self.assertEqual(len(row['sell']),10)
        self.assertEqual(book['account']['bought'],10)

    def test_entry_filters_and_b_wait(self):
        sig = dict(self.signal(),allow=False,above=1)
        book = dict(m.new(),next=self.lock(self.items[:6],sig=sig))
        px = self.px.copy()
        for i,p in enumerate([bar(o=7200),bar(o=12801),bar(divisor=1),None,
                              bar(o=12800,c=12800),bar(o=10000,c=11000)]):
            px[self.keys[i]] = p
        m.settle(book,self.d[1],px)
        self.assertEqual([r[1] for r in book['history'][0]['skip']],['gap','gap','missing','missing'])
        self.assertEqual((book['account']['bought'],book['base']['bought']),(2,0))

    def test_no_mixed_basis(self):
        for quote in (bar(segment='b'),bar(divisor=1),None):
            book = self.start()
            self.tick(book,1)
            px = self.px.copy()
            px[self.keys[0]] = quote
            m.settle(book,self.d[2],px)
            self.assertTrue(book['account']['lots'][0]['broken'])
            for i in range(3,21):
                row = self.tick(book,i,bar(c=13999))
            self.assertEqual(row['sell'][0]['why'],'broken')
            self.assertEqual(book['account']['targets'],0)
            self.assertEqual(book['account']['broken'],1)

    def test_receipt_and_no_backfill(self):
        self.store.late = True
        first = self.save()
        self.assertFalse(first['next']['timely'])
        same = self.save(scan=lambda:self.fail('same-day rescan'))
        self.assertEqual(same,first)
        nxt = self.save(i=2)
        self.assertEqual((nxt['days'],nxt['missed']),(2,2))
        self.assertEqual(nxt['base']['bought']+nxt['account']['bought'],0)
        self.assertEqual(len(self.store.assets),2)

    def test_locked_no_retroactive_picks_or_pairs(self):
        first = self.save()
        self.assertNotIn('seed',first['next'])
        self.assertEqual(first['start'],self.d[1])
        self.assertTrue(first['next']['timely'])
        with self.assertRaises(ValueError):
            self.save(sig=dict(self.signal(),stamp=self.d[0]+'185901'))
        self.save(i=1, scan=lambda:dict(date=self.d[1],items=[]))
        nxt = self.save(i=3)
        self.assertEqual((nxt['days'],nxt['missed']),(3,1))
        self.assertEqual(nxt['account']['bought'],1)
        self.assertEqual(nxt['account']['lots'][0]['age'],3)
        self.assertNotIn('closes',nxt['account']['lots'][0])
        with self.assertRaises(ValueError):
            self.save()

    def test_wrong_or_missing_session(self):
        book = self.start()
        with self.assertRaises(ValueError):
            self.tick(book,2)
        self.save()
        self.frames[61] = self.frames[60]
        with self.assertRaises(ValueError):
            self.save(i=2)


if __name__ == '__main__':
    unittest.main()
