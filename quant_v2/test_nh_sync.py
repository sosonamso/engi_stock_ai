"""No live network. Exercise a private session from quote calls to restore."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import panel
import nh_pair as p
import nh_sync as sync
from test_archive import Memory
from test_panel import now, BlankMeta
from test_nh import Tests as Fixtures, DAY, LAST, Feed, fixture

KEY='offline test'
GROUPS={'2026Q4':[LAST]}
CLOCK=now('20261215','0717')


class Client:
    count=0
    def fetch(self,code,method,count):
        self.count+=1
        if method=='currentInvestor':
            return dict(Output_0=[dict(bsop_date1=DAY,bsop_date2=LAST,acml_vol='3000000',
                frgn_ntby_qty='-1,234',gigwan='-010',program='+1')])
        return fixture(code)[int(method=='period')]


def one():
    return p.read_one(Client(),DAY,'005930',('KOSPI','SAMPLE',False))


class Tests(unittest.TestCase):
    def test_signed_dated(self):
        r=one()
        self.assertEqual(r['flow'],(3000000,-1234,-10,1))
        raw=Client().fetch('005930','currentInvestor',10)['Output_0']
        with self.assertRaisesRegex(ValueError,'absent'):
            p.flow(raw,LAST)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            p.flow(raw+[dict(raw[0],gigwan='50')],DAY)
        with self.assertRaises(ValueError):
            p.flow([dict(raw[0],gigwan='wrong')],DAY)

    def test_gap_first(self):
        self.assertEqual(sync.choose([],DAY,{}),DAY)
        self.assertEqual(sync.choose([panel.DAILY+DAY],'20261215',{}),DAY)
        self.assertEqual(sync.choose([panel.DAILY+DAY],'20261215',{sync.LABEL+DAY+'-123.es1':1}),'20261215')

    def test_halt(self):
        r=one()
        r.pop('flow')
        r['flow_error']='flow absent'
        obj=dict(day=DAY,data={'005930':r})
        self.assertEqual(sync.tables(obj,DAY)[2]['missing_flow'],1)
        r['price']['ACC_TRDVOL']=0
        _,csv,a=sync.tables(obj,DAY)
        self.assertEqual((a['not_traded'],a['missing_flow'],len(csv.splitlines())),(1,0,1))
        r['price']['BAS_DD']=LAST
        with self.assertRaises(ValueError):
            sync.tables(obj,DAY)

    def test_private_round_trip(self):
        store=Memory()
        rows=Fixtures.rows(LAST)
        store.write('2026Q4',KEY,{LAST+'_'+m+'.json':json.dumps(dict(OutBlock_1=v)).encode() for m,v in rows.items()})
        feed=Feed(rows)
        roster={x['ISU_CD']:(m,x['ISU_NM'],False) for m,v in rows.items() for x in v}
        log=io.StringIO()
        with tempfile.TemporaryDirectory() as temp, patch.object(panel,'baseline',return_value=GROUPS), \
             patch.dict(os.environ,{'NH_STAGE':temp,'NAMUH_ONLY':'1'}),contextlib.redirect_stdout(log), \
             patch.object(p.nh,'roster',return_value=roster),patch.object(p.nh,'Quotes',Client):
            folder=Path(temp)
            def run(clock):
                return panel.run(store,KEY,feed,BlankMeta(),clock,groups=GROUPS,validate=False)
            self.assertEqual(run(now(DAY,'0812')),'CURRENT')
            sync.plan(folder,store,KEY,CLOCK)
            p.fetch(folder,DAY)
            path=folder/'pair.json'
            obj=json.loads(path.read_bytes())
            r=next(iter(obj['data'].values()))
            r.pop('flow')
            r['flow_error']='flow absent'
            path.write_bytes(sync.dump(obj))
            with self.assertRaisesRegex(ValueError,'coverage'):
                sync.synchronize(folder,store,KEY)
            self.assertFalse(store.read(sync.LABEL+DAY,KEY))
            self.assertFalse((folder/'quotes.json').exists())
            sync.plan(folder,store,KEY,CLOCK)
            p.fetch(folder,DAY)
            sync.synchronize(folder,store,KEY)
            self.assertEqual(run(CLOCK),'UPDATED')
            self.assertEqual(feed.n,0)
            self.assertEqual(sync.confirm(folder,store,KEY,CLOCK)['paired'],640)
            with self.assertRaises(ValueError):
                sync.confirm(folder,store,KEY,now('20261215','1817'))
            n=len(store.assets)
            sync.plan(folder,store,KEY,CLOCK)
            self.assertEqual(json.loads((folder/'plan.json').read_bytes())['target'],'')
            sync.synchronize(folder,store,KEY)
            self.assertEqual(run(CLOCK),'CURRENT')
            self.assertEqual(len(store.assets),n)
            self.assertNotIn('SAMPLE',log.getvalue())
            self.assertNotIn('1234,',log.getvalue())


if __name__=='__main__':
    unittest.main()
