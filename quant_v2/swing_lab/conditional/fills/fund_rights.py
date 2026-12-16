"""Public series and entitlements for the existing two reference funds."""
from hashlib import sha256
from pathlib import Path
import json
import os
import numpy as np
from .fund_quotes import TICKERS,location,read,fetch,END

IDS=('2ETF01','2ETF54')
URL='https://www.samsungfund.com/api/v1/kodex/divid-info.do?id={}'
REF=('ce6b3e285b4af19af98ddb15cc88dc46a23c933a6e4106d39cdefdf4da73dc8f',
     '9d07e5b7433339ce1e7f70bfff31e1206654544803b66a2606660e837bf5a6f4')
PROOF=('042760c21385fd4328792358d29e7851ccf464af274dff99a8ce788c1ebdd7e1',
       'd8809101b7014b3420ad9df76c431d9e4fad893077607cae6f09d6fc93b31058')


def digest(rows):
    return sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()


def events(series,changes,issuer):
    dates=[t[0] for t in series]
    anchors={}
    for record,pay,amount,taxable in issuer:
        index=dates.index(record)
        ex=dates[index-1]
        if ex in anchors or ex<'20220101' or not record<pay<=END or index<2:
            raise ValueError('record')
        lag=dates.index(pay)-index+1
        if lag!=3 or amount<=0 or not 0<=taxable<=amount:raise ValueError('payout')
        anchors[ex]=(pay,amount,taxable)
    if set(anchors)!={t for t,_ in changes if t>='20220101'}:raise ValueError('ex dates')
    rows=[]
    for t,base in changes:
        if base<=0:raise ValueError('reference')
        verified=t in anchors
        pay,amount,taxable=anchors.get(t,(dates[dates.index(t)+3],base,base))
        if not 0<=amount-base<=4:raise ValueError('reference mismatch')
        rows.append([t,pay,amount,taxable,int(verified),int(amount-base)])
    return rows


def collect(k,reader=read):
    refs={}
    series=fetch(TICKERS[k],reader,refs)
    changes=[[v[0],p[4]-refs[v[0]]]for p,v in zip(series,series[1:]) if p[4]!=refs[v[0]]]
    if digest(changes)!=REF[k]:raise ValueError('reference changes')
    source=json.loads(reader(URL.format(IDS[k])))
    issuer=sorted([[r['basicD'],r['payD'],int(r['dividA']),int(r['taxDividA'])]
                 for r in source['dividList'] if '20220101'<=r['basicD']<=END])
    if digest(issuer)!=PROOF[k]:raise ValueError('fund history changed')
    return series,events(series,changes,issuer)


def save():
    dest=location()
    dest.parent.mkdir(mode=0o700,exist_ok=True)
    out=[collect(i) for i in range(2)]
    dest.write_text(json.dumps([s for s,_ in out]))
    dest.with_name('public-payments.json').write_text(json.dumps([r for _,r in out]))
    print('FUND_CASH_CHECK',*[len(s)for _,s in out],flush=True)


def schedule(dates,records=None):
    if records is None:records=json.loads(location().with_name('public-payments.json').read_text())
    loc={d:i for i,d in enumerate(dates)}
    pay={}
    stats=np.zeros((2,5))
    for k,events_ in enumerate(records):
        for t,d,amount,taxable,observed,delta in events_:
            if t not in loc:continue
            i=loc[t]
            if d not in loc or i==0 or loc[d]<=i:raise ValueError('partial right')
            pay.setdefault(i,[]).append((k,loc[d],amount,taxable))
            stats[k]+=np.array([1,observed,delta>0,amount,taxable])
    return pay,stats


class Payments:
    """Credit ex-date rights on prior units, settle only after payment close."""
    def __init__(self,codes,size,rate):
        if not 0<=rate<=1:raise ValueError('tax')
        self.codes=codes
        self.rate=rate
        self.due=np.zeros(size)
        self.claim=self.gross=self.tax=self.collected=self.count=self.peak=0.
        self.last=0

    def after_close(self,i,units):
        if i!=self.last+1:raise ValueError('clock')
        self.last=i
        for k,d,amount,taxable in self.codes.get(i,()):
            if not i<d<len(self.due) or units[k]<0:raise ValueError('settlement')
            gross=units[k]*amount
            tax=units[k]*taxable*self.rate
            value=gross-tax
            self.count+=int(units[k]>0)
            self.gross+=gross
            self.tax+=tax
            self.claim+=value
            self.due[d]+=value
        self.peak=max(self.peak,self.claim)
        cash=self.due[i]
        self.collected+=cash
        self.claim-=cash
        assert self.claim>=-.0001
        return cash,self.claim

    def reconcile(self):
        assert self.last+1==len(self.due) and abs(self.claim)<.0001
        assert abs(self.gross-self.tax-self.collected)<.0001
        return dict(gross=self.gross,tax=self.tax,collected=self.collected,
                    count=self.count,pending=self.peak)


if __name__=='__main__':
    os.umask(0o077)
    save()
