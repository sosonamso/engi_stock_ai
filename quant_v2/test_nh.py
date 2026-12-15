"""Offline fixtures only. Never send orders, read accounts or consume real credentials."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from threading import Event
from unittest.mock import patch

import clean
import nh_plug as plug
import nh_sources as src
import nh_stage as stage
import panel
from test_archive import Memory
from test_panel import now, BlankMeta

DAY='20261214'
LAST='20261211'


def fixture(code='005930',day=DAY):
    daily={'Output_0':[dict(bsop_date=day,stck_oprc='1000',stck_hgpr='1100',stck_lwpr='950',
          stck_clpr='1010',acml_vol='3000000',acml_tr_pbmn='3000000000',
          prdy_vrss_sign='2',prdy_vrss='10',prdy_ctrt='1.00')]}
    if day==LAST:
        daily['Output_0'][0].update(stck_clpr='1000',prdy_vrss_sign='3',prdy_vrss='0',prdy_ctrt='0')
    summary={'Output_0':dict(iem_cd=code,lstn_stcn='200000',bsop_date=day),
             'Output_1':[dict(bsop_date=day,stck_sdpr='1000',stck_prpr=daily['Output_0'][0]['stck_clpr'])]}
    return daily,summary


def record(code,market):
    buf=bytearray(b' '*236+b'\n')
    buf[:6]=code.encode()
    buf[6:7]=market
    buf[7:48]=('#테스트'.encode('cp949')).ljust(41)
    return buf


class Feed:
    n=0
    def __init__(self,rows):
        self.rows=rows

    def get(self,day,m):
        self.n+=1
        return json.dumps(dict(OutBlock_1=self.rows[m])).encode()


class Tests(unittest.TestCase):
    def test_collect_both_markets_and_write_staged_day(self):
        class Client:
            count=0
            cancel=Event()
            def fetch(self,code,method,count):
                self.count+=1
                return fixture(code)[int(method=='period')]
        items={'005930':('KOSPI','A',False),'035900':('KOSDAQ','B',False),
               '000010':('KOSPI','C',False)}
        with tempfile.TemporaryDirectory() as root,patch.object(stage,'roster',return_value=items), \
             patch.object(stage,'Quotes',Client),patch.dict(os.environ,{'NHPLUG_APP_KEY':'test-only',
             'NHPLUG_APP_SECRET':'test-only'}),contextlib.redirect_stdout(io.StringIO()):
            folder=Path(root)
            (folder/'plan.json').write_text(json.dumps({'target':DAY}))
            stage.run(folder)
            obj=json.loads((folder/'quotes.json').read_text())
            self.assertEqual(obj['day'],DAY)
            self.assertEqual({k:[r['ISU_CD'] for r in v] for k,v in obj['markets'].items()},
                             {'KOSPI':['000010','005930'],'KOSDAQ':['035900']})
            self.assertFalse((folder/'quotes.tmp').exists())

    def test_intraday_does_not_replace_completed_close(self):
        items={'005930':('KOSPI','A',False),'035900':('KOSDAQ','B',False),
               '000010':('KOSPI','C',False),'000020':('KOSDAQ','D',False)}
        class Client:
            def fetch(self,code,method='period',count=6):
                a,b=fixture(code)
                old,other=fixture(code,LAST)
                a['Output_0']+=old['Output_0']
                b['Output_1']+=other['Output_1']
                b['Output_1'][0]['stck_prpr']='999'
                return a if method=='currentDaily' else b
        with patch.object(plug,'roster',return_value=items),patch.object(plug,'Quotes',Client), \
             patch.dict(os.environ,{'NHPLUG_APP_KEY':'test','NHPLUG_APP_SECRET':'test'}), \
             patch.object(stage,'fetch_one',return_value={'LIST_SHRS':1}), \
             contextlib.redirect_stdout(io.StringIO()) as log:
            with patch('posting.target',return_value=LAST):
                plug.diagnostics()
            self.assertIn('NH_PROBE_OK',log.getvalue())
            with patch('posting.target',return_value='20261215'),self.assertRaises(plug.Unavailable):
                plug.diagnostics()

    def test_transient_gap(self):
        class Client:
            cancel=Event()
            missing=True
            def fetch(self,code,method,count):
                if code=='000010' and self.missing:
                    self.missing=False
                    return {'Output_0':[]}
                return fixture(code)[int(method=='period')]
        items={'005930':('KOSPI','A',False),'035900':('KOSDAQ','B',False),
               '000010':('KOSPI','C',False)}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            markets=stage.collect_day(Client(),items,DAY)
        self.assertEqual(len(markets['KOSPI']),2)
        self.assertIn('missing day',out.getvalue())
        self.assertIn('unresolved 0',out.getvalue())
        self.assertNotIn('000010',out.getvalue())

    def test_halts_only_on_same_day(self):
        today=stage.dt.datetime.now(stage.KST).strftime('%Y%m%d')
        items={'005930':('KOSPI','A',False),'035900':('KOSDAQ','B',False),
               '000010':('KOSPI','C',True)}
        def fetch(client,code,item,day,issues=None):
            return None if code=='000010' else {'ISU_CD':code}
        class Client:
            cancel=Event()
        with patch.object(stage,'fetch_one',side_effect=fetch),contextlib.redirect_stdout(io.StringIO()):
            obj=stage.collect_day(Client(),items,today)
            self.assertEqual(obj['KOSPI'][0]['NH_STATUS'],'MASTER_HALTED')
            with self.assertRaises(plug.Unavailable):
                stage.collect_day(Client(),items,'20180611')
            items['000010']=('KOSPI','C',False)
            with self.assertRaises(plug.Unavailable):
                stage.collect_day(Client(),items,today)

    def test_dates(self):
        for value in ('20261214','2026-12-14','2026/12/14','26.12.14','261214',20261214):
            self.assertEqual(plug.trading_date(value),DAY)
        for value in ('1214','00000000','20260230','14-12-2026','2026/12-14',None):
            self.assertFalse(plug.trading_date(value))

    def test_master(self):
        fund=record('000040',b'1')
        fund[165]=ord('8')
        master=plug.instruments(bytes(record('1234A0',b'4')+fund+record('000010',b'1')+record('000050',b'A')))
        self.assertEqual(master,{'1234A0':('KOSDAQ','테스트',False),'000010':('KOSPI','테스트',False)})
        with self.assertRaises(plug.Unavailable):
            plug.instruments(fund[:-1])
        with self.assertRaises(plug.Unavailable):
            plug.instruments(bytes(record('000010',b'1')*2))

    def test_no_futures_or_duplicates(self):
        x,y=fixture()
        def result():
            return stage.make_row(DAY,'005930',('KOSPI','TEST',False),x,y)
        y['Output_0']['bsop_date']='20261215'
        self.assertIsNone(result()['LIST_SHRS'])
        y['Output_0']['bsop_date']=DAY
        self.assertEqual(result()['MKTCAP'],202000000)
        r=x['Output_0'][0]
        r.update(prdy_vrss_sign='5',prdy_ctrt='0.98',acml_tr_pbmn='3000000')
        y['Output_1'][0]['stck_sdpr']='1020'
        self.assertEqual(clean.reference_price(result(),1010),1020)
        self.assertEqual(result()['ACC_TRDVAL'],3000000000)
        r.update(acml_tr_pbmn='-1')
        with self.assertRaises(ValueError):
            result()
        r.update(acml_tr_pbmn='3000000',bsop_date=LAST)
        with self.assertRaises(ValueError):
            result()
        r['bsop_date']=DAY
        x['Output_0'].append(r)
        with self.assertRaises(ValueError):
            result()

    def test_turnover_is_nullable_only_for_crosschecked_close(self):
        import collect
        daily,series=fixture()
        for value in ('0','17'):
            daily['Output_0'][0]['acml_tr_pbmn']=value
            row=stage.make_row(DAY,'005930',('KOSPI','A',False),daily,series)
            self.assertIsNone(row['ACC_TRDVAL'])
            self.assertEqual(row['NH_REPORTED_AMOUNT'],int(value))
            parsed=collect.parse(DAY,'KOSPI',[row])[0]
            self.assertIsNone(parsed[9])
            self.assertEqual(parsed[-1],'')
            row.pop('NH_PERIOD_CLOSE')
            self.assertEqual(collect.parse(DAY,'KOSPI',[row])[0][-1],'CHECK')
        series['Output_1'][0]['stck_prpr']='1009'
        with self.assertRaisesRegex(ValueError,'period close'):
            stage.make_row(DAY,'005930',('KOSPI','A',False),daily,series)
        series['Output_1']=[]
        series['Output_0']['stck_sdpr']='1000'
        with self.assertRaisesRegex(ValueError,'period close'):
            stage.make_row(DAY,'005930',('KOSPI','A',False),daily,series)

    def test_reference_checks(self):
        daily,series=fixture()
        def get():
            return stage.make_row(DAY,'005930',('KOSPI','TEST',False),daily,series)
        daily['Output_0'][0].update(prdy_vrss_sign='-',prdy_vrss='-10',prdy_ctrt='-0.98')
        series['Output_1'][0].update(stck_sdpr='1020')
        self.assertEqual(get()['CMPPREVDD_PRC'],-10)
        series['Output_1'][0].update(stck_sdpr='1015')
        with self.assertRaisesRegex(ValueError,'difference'):
            get()
        series['Output_1'][0].update(bsop_date=LAST)
        with self.assertRaisesRegex(ValueError,'no reference'):
            get()
        series['Output_0']['stck_sdpr']='1020'
        self.assertEqual(get()['CMPPREVDD_PRC'],-10)
        series['Output_1'][0].update(bsop_date=DAY,stck_prpr='1009')
        with self.assertRaisesRegex(ValueError,'period close'):
            get()

    def test_scoped_requests(self):
        with patch.dict(os.environ,{'NHPLUG_APP_KEY':'fake-only','NHPLUG_APP_SECRET':'test-only'}), \
             patch.object(plug,'request',side_effect=[(200,dict(access_token='test-token')),(200,fixture()[0]),(200,fixture()[1])]) as send, \
             patch.object(plug.http.client,'HTTPSConnection'),patch.object(plug.time,'sleep'), \
             contextlib.redirect_stdout(io.StringIO()) as log:
            c=plug.Quotes()
            one=stage.fetch_one(c,'005930',('KOSPI','SAMPLE',False),DAY)
            self.assertEqual(one['TDD_CLSPRC'],1010)
            with self.assertRaises(plug.Unavailable):
                c.fetch('005930','other')
            self.assertEqual(send.call_count,3)
            for call in send.call_args_list[1:]:
                self.assertIn(call.args[1],[plug.PREFIX+'period',plug.PREFIX+'currentDaily'])
                fields=json.loads(call.args[2])['Input_0']
                self.assertEqual((fields['view_main_yn'],fields['market_cd']),('Y','KRX'))
            self.assertNotIn('test-',log.getvalue())

    @staticmethod
    def rows(day):
        def generate(m,start):
            result=[]
            for k in range(start,start+320):
                code=str(k).zfill(6)
                result.append(stage.make_row(day,code,(m,'SAMPLE',False),*fixture(code,day)))
            return result
        return dict(KOSPI=generate('KOSPI',1000),KOSDAQ=generate('KOSDAQ',2000))

    def test_fallback_and_cutoff(self):
        state=clean.make_state()
        clean.advance(state,LAST,self.rows(LAST))
        nh=self.rows(DAY)
        backup=Feed(self.rows(DAY))
        with tempfile.TemporaryDirectory() as root,contextlib.redirect_stdout(io.StringIO()):
            def put():
                (Path(root)/'quotes.json').write_text(json.dumps(dict(day=DAY,provider='NH_PLUG',
                    market='KRX',session='regular',markets=nh)))
            def choose(when=DAY):
                return src.choose(Path(root),DAY,state,backup,now(when,'1817'),panel.pair_status)[2]
            self.assertEqual(choose(),'KRX_FALLBACK')
            put()
            self.assertEqual(choose(),'NH_PLUG')
            self.assertEqual(state['day'],LAST)
            before=backup.n
            self.assertEqual(choose('20270201'),'NH_PLUG')
            self.assertEqual(backup.n,before)
            backup.rows['KOSPI'][0]['TDD_CLSPRC']=1040
            self.assertEqual(choose(),'KRX_FALLBACK')
            nh['KOSDAQ']=[]
            put()
            self.assertEqual(choose(),'KRX_FALLBACK')
            self.assertEqual(choose('20270201'),'WAITING')

    def test_no_reissue_when_current(self):
        with tempfile.TemporaryDirectory() as root,patch.object(stage,'Quotes') as start:
            (Path(root)/'plan.json').write_text('{"target":""}')
            stage.run(Path(root))
            start.assert_not_called()

    def test_ledger(self):
        with tempfile.TemporaryDirectory() as root,patch.dict(os.environ,{'NH_STAGE':root}), \
             contextlib.redirect_stdout(io.StringIO()):
            def write(day):
                return {day+'_'+m+'.json':json.dumps(dict(OutBlock_1=v)).encode() for m,v in self.rows(day).items()}
            store=Memory()
            store.write('2026Q4','test',write(LAST))
            (Path(root)/'quotes.json').write_text(json.dumps(dict(day=DAY,provider='NH_PLUG',
                market='KRX',session='regular',markets=self.rows(DAY))))
            feed=Feed(self.rows(DAY))
            def go():
                return panel.run(store,'test',feed,BlankMeta(),now(DAY,'1817'),groups={'2026Q4':[LAST]},validate=False)
            self.assertEqual(go(),'UPDATED')
            record=store.read(panel.DAILY+DAY,'test')
            self.assertEqual(json.loads(record['source.json'])['source'],'NH_PLUG')
            self.assertEqual(go(),'CURRENT')
            self.assertEqual(feed.n,2)


if __name__=='__main__':
    unittest.main()
