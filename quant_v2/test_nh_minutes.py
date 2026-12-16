import contextlib
import io
import json
import unittest
from unittest.mock import Mock,patch
import nh_minutes as m


class CheckInput(unittest.TestCase):
    def test_fixed(self):
        p=json.loads(m.request_body('005930',1,500,m.END))
        body=p['Input_0']
        self.assertEqual((body['market_cd'],body['gubun'],body['view_main_yn']),('KRX','5','Y'))
        self.assertEqual((body['xtick'],body['today_cls_code'],body['array_cnt']),('1','0','500'))
        for args in [('x',1,100,m.END),('005930',2,100,m.END),
                     ('005930',1,9999,m.END),('005930',1,20,'20261230')]:
            with self.assertRaises(ValueError):m.request_body(*args)

    def test_parse(self):
        row=dict(bsop_date='2026/12/16',bsop_time='090000',stck_oprc='1100',
                 stck_hgpr=1200,stck_lwpr=1000,stck_prpr=1050,vol=400)
        bar=m.parse(row)
        self.assertEqual((bar.day,bar.clock,bar.v),(m.END,0,400))
        self.assertEqual(m.parse(dict(row,bsop_time='15:30:00')).clock,390)
        q=m.summarize([row,row,dict(row,vol=-1),dict(row,bsop_time='093027')])
        self.assertEqual([q[k] for k in ('valid','duplicates','price','hour')],[2,1,1,1])
        self.assertNotIn('1100',json.dumps(q))

    def test_scope(self):
        with patch.object(m.nh,'Quotes') as q,patch.object(m.http.client,'HTTPSConnection') as conn, \
                patch.object(m.nh,'request',return_value=(200,{'Output_1':[{}]})) as call, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            q.return_value.slot.return_value='dummy-only'
            s=m.Pages()
            self.assertEqual(s.get('005930',5,500,'','page'),([{}],''))
            self.assertEqual(conn.call_args.args[:2],('api.nhplug.com',8443))
            self.assertEqual(call.call_args.args[1],'/krstock/quote/v1/period')
            self.assertEqual(call.call_args.args[-1]['cts_flag'],'Y')
            with self.assertRaises(ValueError):s.get('005930',5,100,'','bad\r\n')
            with self.assertRaises(ValueError):s.get('005930',-1,100,'')
            self.assertEqual(call.call_count,1)
            self.assertEqual(out.getvalue(),'')
            s.end()

    def test_header(self):
        q=Mock()
        get=q.getresponse.return_value.getheader
        get.side_effect=['Y','1234XX']
        page=m.HeaderView(q)
        page.getresponse()
        self.assertEqual(page.more,'1234XX')
        get.side_effect=['Y','xx\ntest']
        page=m.HeaderView(q)
        page.getresponse()
        self.assertFalse(page.more)

    def test_volume_audit(self):
        from nh_minute_sample import daily_check
        quotes=Mock()
        current=dict(bsop_date='20261216',stck_oprc=100,stck_hgpr=110,stck_lwpr=99,stck_clpr=108,
                     acml_vol='11000',ignored='not stored')
        quotes.fetch.return_value=dict(Output_0=[current,dict(current,bsop_date='20261217')])
        q=daily_check(quotes,'005930')
        self.assertEqual(q,{'regular':{'20261216':[100,110,99,108,11000]},'whole':{'20261216':[100,110,99,108,11000]}})
        self.assertEqual([i.args for i in quotes.fetch.call_args_list],[('005930','currentDaily',40)]*2)
        self.assertEqual([i.kwargs for i in quotes.fetch.call_args_list],[{'all_hours':False},{'all_hours':True}])
        quotes.fetch.return_value['Output_0']=[current,current]
        with self.assertRaises(ValueError):daily_check(quotes,'005930')

    def test_next_dated(self):
        import datetime as dt
        from nh_next_close import quote,permitted
        t=dt.datetime(2026,12,17,6,34,tzinfo=dt.timezone.utc)
        self.assertFalse(permitted(t))
        self.assertTrue(permitted(t+dt.timedelta(minutes=1)))
        r=Mock()
        today=dict(bsop_date='20261217',stck_oprc=12000,stck_clpr=11000,
                   stck_hgpr=12000,stck_lwpr=10800,acml_vol=100000,prdy_vrss=-500)
        r.quotes.fetch.return_value=dict(Output_0=[today,dict(today,bsop_date='20261216')])
        v=dict(today,bsop_time='153000',vol=150,stck_prpr=11000)
        r.get.return_value=([v,dict(v,bsop_date='20261216')],'')
        q=quote(r,'000000')
        r.get.assert_called_once_with('000000',1,500,'')
        r.quotes.fetch.assert_called_once_with('000000','currentDaily',4,all_hours=False)
        self.assertEqual(q['daily'][-1],500)
        self.assertEqual(q['minutes'],[[390,12000,12000,10800,11000,150]])
        r.quotes.fetch.return_value={'Output_0':[]}
        self.assertEqual(quote(r,'000000')['daily'],[])

    def test_ordinary(self):
        from nh_orb_sample import checks
        q=Mock()
        rec=dict(bsop_date='20261216',stck_oprc=100,stck_hgpr=110,stck_lwpr=99,stck_clpr=108,
                 acml_vol=11000,prdy_vrss=-7,extra='forbidden')
        q.fetch.return_value={'Output_0':[rec,dict(rec,bsop_date='20261217')]}
        z=checks(q,'000000')
        self.assertEqual(z,{'20261216':[100,110,99,108,11000,7]})
        q.fetch.assert_called_once_with('000000','currentDaily',40,all_hours=False)
