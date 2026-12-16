import datetime
import json
from pathlib import Path
import tempfile
import os
import unittest
from unittest.mock import patch
import numpy as np
from .filings import FIELDS,document,amounts
from .releases import connect,record,releases,ordinal,WIDTH
from .earnings import features,indicators,formal,arrange


def reports():
    return {'000001':[
        ['20220513',8089,'예시',[1,.15,.03,300,200,.5,.12]],
        ['20220810',8090,'예시',[1,.21,.02,340,200,.70,.15]],
        ['20220906',8089,'예시',None],
        ['20221107',8091,'예시',None],
        ['20230307',8092,'예시',[0,.20,-.01,10,-15,None,.08]]]}


class Disclosures(unittest.TestCase):
    def test_receipt(self):
        doc=('000001','예 시',2022,'Q1','2022Q1','20220513000222')
        self.assertEqual(document(doc)[1],['20220513',8089,43])
        for stamp in ('20220713','20261215000001','20220331000001'):
            self.assertIsNone(document(doc[:-1]+(stamp,)))
        self.assertIsNone(document(doc[:-2]+('2021Q1',doc[-1])))

    def test_accounts(self):
        a={k:{v} for k,v in zip(FIELDS,[(120,100),(10,5),(30,20)])}
        out=amounts({'OFS':a})
        self.assertEqual((out[0],out[5]),(0,.50))
        self.assertIsNone(amounts({'OFS':a,'CFS':{}}))
        a[FIELDS[0]].add((150,170))
        self.assertIsNone(amounts({'OFS':a}))

    def test_age_identity_and_supersession(self):
        tab=releases(reports())
        def get(day,name='예시'):
            return record(tab,'000001',name,day,ordinal(day))
        self.assertIsNone(get('20220513'))
        self.assertIsNone(get('20220516','다른회사'))
        self.assertEqual(get('20220516')[1],8089)
        self.assertEqual(get('20220810')[1],8089)
        self.assertEqual(get('20220907')[1],8090)
        self.assertIsNone(get('20221108'))
        self.assertIsNone(get('20240507'))
        a=np.array([get('20220516'),get('20220907'),get('20230310'),[np.nan]*WIDTH],float)
        d=np.array(list(map(ordinal,['20220516','20220907','20230310','20230310'])))
        g=indicators(a,d)
        np.testing.assert_array_equal(g['fast'],[False,True,False,False])
        np.testing.assert_array_equal(g['back'],[False,False,True,False])
        q=formal(a,d)
        self.assertTrue(np.isfinite(features(a,d)).all())
        np.testing.assert_array_equal(q['unknown'],[False,False,False,True])
        np.testing.assert_array_equal(q['triple'],[True,True,False,False])
        self.assertEqual(arrange([[2,1,3,0]],q['triple']),[[1,0,2,3]])

    def test_lag(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'RUNNER_TEMP':tmp}):
            root=Path(tmp)
            (root/'lead_public_releases.json').write_text(json.dumps(reports()))
            keys=[(1,b'000001'),(1,b'000002')]
            names={keys[0]:'예시',keys[1]:'미상'}
            dates=[(datetime.date(2022,5,6)+datetime.timedelta(i)).strftime('%Y%m%d')
                   for i in range(19)]
            dates=['2020010'+str(i) for i in range(1,7)]+dates
            frames=[((d,None,keys,np.ones((2,2)),None),names) for d in dates]
            self.assertEqual(len(list(connect(frames,root))),len(dates))
            z=np.fromfile(root/'statements',dtype='f8').reshape(-1,2,2,WIDTH)
            self.assertEqual(np.where(np.isfinite(z[:,0,0,0]))[0][0],14)
            self.assertEqual(np.where(np.isfinite(z[:,0,1,0]))[0][0],19)
            self.assertTrue(np.isnan(z[:,1]).all())
