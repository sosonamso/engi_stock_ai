"""Read-only replay of the last comparison. Never print forecasts or instruments."""
import datetime as dt
from functools import partial
import json
import re
import numpy as np

import b_web as b
import forward
import four
import four_models


class Reader:
    """Prevent a missing checkpoint from being filled by an audit."""
    def __init__(self, store):
        self.assets = store.assets
        self.read = store.read
        self._store = store

    def write(self, *args, **kwargs):
        raise ValueError('audit attempted a write')

    def request(self, path):
        if not re.fullmatch(r'/releases/assets/\d+',path):
            raise ValueError('receipt only')
        return self._store.request(path)


def reconcile(book):
    if book['version']!=four.VERSION or set(book['accounts'])!=set(four.NAMES):
        raise ValueError('accounts')
    if (book['capital']!=forward.START or len(book['history'])!=min(book['days'],90)
            or book['missed']>book['days']):
        raise ValueError('account horizon')
    history=book['history']
    if history and (history[-1]['date']!=book['next']['date']
                    or [r['date'] for r in history[1:]]!=b.posting.sessions_after(history[0]['date'],history[-1]['date'])):
        raise ValueError('missing settlement')
    for key,account in book['accounts'].items():
        lots=account['lots']
        marked=sum(t['opening']*t['qty']*t['mark'] for t in lots)
        unclosed=marked-sum(t['cost'] for t in lots)
        if (not np.isfinite([marked,unclosed,account['cash'],account['nav']]).all()
                or abs(account['nav']-account['cash']-marked)>.01
                or abs(account['nav']-forward.START-account['realized']-unclosed)>.01
                or account['bought']!=len(lots)+account['exits']
                or len(set(v['code'] for v in lots))!=len(lots)
                or len(lots)>10 or account['wins']>account['exits']
                or (history and history[-1]['accounts'][key]['nav']!=round(account['nav']))):
            raise ValueError('cash or inventory')
        if not history and account!=four.opening():
            raise ValueError('nonempty first account')


def verify(archive,key):
    store=Reader(archive)
    dates=sorted(m[1] for name in store.assets
                 if (m:=re.fullmatch(four.PREFIX+r'(\d{8})-\d+-[a-f0-9]{64}\.es1',name)))
    if not dates:
        return
    if len(set(dates))!=len(dates):
        raise ValueError('ambiguous checkpoint')
    day=dates[-1]
    book=json.loads(store.read(four.PREFIX+day,key)['book.json'])
    source=json.loads(store.read(forward.PREFIX+day,key)['book.json'])['next']
    if day!=source['date'] or four.source(source)!=book['source']:
        raise ValueError('original B journal')
    reconcile(book)
    locked=book['next']
    then=dt.datetime.strptime(locked['stamp'],'%Y%m%d%H%M%S').replace(tzinfo=b.collect.KST)
    if then>b.collect.today():
        raise ValueError('future seal')
    # When prices have advanced, take a strict prefix ending on the sealed date.
    _,_,plan,done,_=b.fs.partitions(store,b.panel.baseline())
    if len(plan)!=len(done) or b.fs.PREFIX+day not in done:
        raise ValueError('features not ready')
    offset=sum(1 for part in plan if len(part)==len(b.fs.PREFIX)+8 and part>b.fs.PREFIX+day)
    frames,sources,names=b.latest_frames(store,key,61+offset,reader=partial(b.data.frame,bars=True))
    forecasts,atr=four_models.forecast(store,key,source,frames[:61],sources,names)
    frozen=four.lock(source,forecasts,atr,then)
    if set(frozen)!=set(locked):
        raise ValueError('shape changed')
    for k in frozen:
        if k=='forecast':
            if set(frozen[k])!=set(locked[k]):
                raise ValueError('prediction keys')
            for m in frozen[k]:
                if not np.allclose(frozen[k][m],locked[k][m],atol=1e-7,rtol=0):
                    raise ValueError('cache prediction changed')
        elif frozen[k]!=locked[k]:
            raise ValueError('signal drift')
    confirmed=four.receipt(store,book)
    print('FOUR_REVIEW_OK',day,locked['entry'],confirmed,book['days'],
          'on-time' if locked['timely'] else 'late',flush=True)
