from collections import Counter
import json
import unittest
from .clocksample import summarize
from .clock import check_quotes,match


def sample():
    rows=[]
    for i,date in enumerate(['20261208','20261209']):
        clocks=['0900','0901','0902','0903','0904','1530','1959']
        for at in clocks:
            p=11000 if at=='1959' else 10000
            hi=10500 if i and at=='0903' else p
            rows.append(dict(localDateTime=date+at+'00',openPrice=p,currentPrice=p,
                             highPrice=hi,lowPrice=9970,accumulatedTradingVolume=10))
    return summarize(json.dumps(rows),0)


class CompareProviders(unittest.TestCase):
    def test_match(self):
        tape=[('000000',sample())]
        q=Counter()
        data={(0,b'000000'):(1,10000,10000,10000,9970,10000,10000,9970,10000,60)}
        check_quotes(q,tape,data,'20261208')
        self.assertEqual([q[k+'OK'] for k in 'OHLCV'],[1]*5)
        self.assertEqual(q['lateOK'],0)
        check_quotes(q,tape,data,'20261209')
        self.assertEqual(q['H'],2)
        self.assertEqual(q['HOK'],1)
        self.assertEqual(q['allPrices'],0)
        self.assertTrue(tape[0][1]['20261209']['proof'])

    def test_record(self):
        tape=[('000000',sample())]
        keys=[(0,f'{i:06d}'.encode()) for i in range(10)]
        data={k:(1,10000,10000,10000,9970,10000,10000,9970,10000,60) for k in keys}
        rows=[dict(code=k[1].decode(),market='KOSPI',close=10000) for k in keys]
        record=dict(date='20261208',entry='20261209',allow=True,timely=False,stocks=rows)
        result=match(record,keys[::-1],data,tape)
        self.assertEqual(result['offset'],list(range(9,-1,-1)))
        self.assertFalse(result['timely'])
        self.assertEqual(result['observed'],[(9,[1,1])])
        self.assertNotIn('000000',json.dumps(result))
