"""Offline KRX daily strength fixtures. No secrets, live requests or orders."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nh_pair as pair

DAY='20261229'
CODE='000001'
ITEM=('KOSPI','FIXTURE',False)


def bar(**changes):
    row=dict(bsop_date=DAY,acml_vol='100',stck_oprc='100',stck_hgpr='101',
             stck_lwpr='99',stck_clpr='101',acml_tr_pbmn='10000',
             prdy_vrss='1',prdy_ctrt='1.00')
    return dict(row,**changes)


class Client:
    def __init__(self,rows):
        self.rows=rows
        self.calls=[]

    def fetch(self,code,method,count):
        self.calls.append((code,method,count))
        if method=='currentDaily':
            return dict(Output_0=self.rows)
        if method=='period':
            return dict(Output_0=dict(iem_cd=code,bsop_date='20261230',cttr='970'),
                        Output_1=[dict(bsop_date=DAY,stck_sdpr='100',stck_prpr='101')])
        if method=='currentInvestor':
            return dict(Output_0=[dict(bsop_date1=DAY,acml_vol='100',
                frgn_ntby_qty='1',gigwan='2',program='3')])
        raise AssertionError(method)


class Tests(unittest.TestCase):
    def test_exact_day(self):
        c=Client([bar(bsop_date='20261230',cttr='180'),bar(cttr=' 107.40 % ')])
        r=pair.read_one(c,DAY,CODE,ITEM)
        self.assertEqual(r['strength'],dict(status='observed',raw='107.40 %',value='107.40'))
        self.assertEqual(r['flow'],(100,1,2,3))
        self.assertEqual(c.calls,[(CODE,m,20) for m in ('currentDaily','period','currentInvestor')])
        old=pair.read_one(Client([bar()]),DAY,CODE,ITEM)
        self.assertEqual(old.pop('strength'),dict(status='missing'))
        self.assertEqual(old,{k:v for k,v in r.items() if k!='strength'})
        self.assertFalse(pair.needs_retry(old))

    def test_rejected_dates(self):
        for rows,error in [([bar(bsop_date='20261230',cttr='90')],'missing day'),
                           ([bar(cttr='5'),bar(cttr='6')],'duplicate')]:
            r=pair.read_one(Client(rows),DAY,CODE,ITEM)
            self.assertEqual(r['price_error'],error)
            self.assertNotIn('strength',r)

    def test_no_trade(self):
        for halted,status in ((True,'halted'),(False,'inactive')):
            c=Client([bar(acml_vol='0',cttr='0')])
            r=pair.read_one(c,DAY,CODE,(*ITEM[:2],halted))
            self.assertEqual(r['strength'],dict(status=status))
            self.assertFalse(pair.needs_retry(r))
            self.assertEqual(len(c.calls),2)

    def test_values(self):
        for bad in [True,{},'malformed',-1,'7,5','0e0','99%%','NaN',float('inf')]:
            r=pair.read_one(Client([bar(cttr=bad)]),DAY,CODE,ITEM)
            self.assertEqual(r['strength'],dict(status='invalid'))
            self.assertFalse(pair.needs_retry(r))
        for blank in [None,'',' ']:
            self.assertEqual(pair.daily_strength(bar(cttr=blank),10),dict(status='missing'))
        self.assertEqual(pair.daily_strength(bar(cttr=0),1),dict(status='zero',raw='0',value='0'))
        self.assertEqual(pair.daily_strength(bar(cttr='1,000.5'),1)['value'],'1000.5')

    def test_existing_cache_unchanged(self):
        with tempfile.TemporaryDirectory() as d, patch.object(pair.nh,'Quotes') as quotes, \
                contextlib.redirect_stdout(io.StringIO()):
            p=Path(d)/'pair.json'
            old=pair.read_one(Client([bar()]),DAY,CODE,ITEM)
            old.pop('strength')
            before=json.dumps(dict(day=DAY,data={CODE:old}))
            p.write_text(before)
            pair.fetch(p.parent,DAY)
            self.assertEqual(p.read_text(),before)
            quotes.assert_not_called()


if __name__=='__main__':
    unittest.main()
