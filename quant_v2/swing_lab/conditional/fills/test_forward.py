from types import SimpleNamespace
import unittest
import numpy as np
from .forward import digest,frozen,cases,summary,daily_digest


class Blind(unittest.TestCase):
    def test_date(self):
        q={'date':'20261216','entry':'20261217','timely':True,'allow':True,
           'stocks':[dict(market='A',code=str(i),close=100,stop=.07) for i in range(10)]}
        self.assertEqual(len(frozen(q)),10)
        self.assertNotEqual(digest(frozen(q)),digest(frozen(dict(q,stocks=q['stocks'][::-1]))))
        for e in [dict(entry='20261218'),dict(allow=False),dict(timely=False)]:
            with self.assertRaises(ValueError):frozen(dict(q,**e))
        self.assertIsNone(daily_digest({}))
        values={i:[50,60,45,49,300,4] for i in range(100)}
        self.assertEqual(daily_digest(values),daily_digest({i:v[:5] for i,v in values.items()}))

    def test_no_micro_pnl(self):
        n=90
        db=SimpleNamespace(top=[list(range(10))],sid=np.arange(n),public=np.arange(10,n),
            x=np.ones((n,50)),ohlcv=np.full((1,n,5),10000),
            exchange_data=np.zeros((n,2)),lut=np.arange(n)[None,:])
        db.x[:,44]=np.log1p(1.e10)
        bars=[[1,10000,10100,9950,10100,300],[2,10100,10100,10010,10050,500],[390,10900,10900,10900,10900,400]]
        raw=[dict(daily=[10000,10900,9950,10900,1200,900],minutes=bars) for _ in range(n)]
        checks,groups,fp=cases(db,raw)
        self.assertEqual(checks['signal']['strict'],10)
        self.assertEqual([c.budget for c in groups['signal']],[1.e7]*8+[5.e6]*2)
        q=summary(groups['signal'],'breakout','signal')
        self.assertEqual((q['fills'],q['partial']),(10,10))
        self.assertIn('closeEV',q)
        raw[2]=dict(raw[2],daily=[10000,10900,9950,10900,1200,500])
        _,groups,_=cases(db,raw)
        z=summary(groups['signal'],'start','signal')
        self.assertEqual(z['fills'],9)
        self.assertNotIn('closeEV',z)
        self.assertEqual(len(groups['public']),80)
