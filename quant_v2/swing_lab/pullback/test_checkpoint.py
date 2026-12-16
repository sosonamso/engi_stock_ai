from types import SimpleNamespace
from unittest.mock import patch
import json,os,tempfile
from pathlib import Path
import unittest
from .. import rebuild
import numpy as np
from .checkpoint import persist,score_day,decode
from .test_events import quotes
from ..data import C


class Archive(unittest.TestCase):
    def test_owner_extension_requires_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'request'
            with patch.dict(os.environ,GITHUB_EVENT_NAME='workflow_dispatch',GITHUB_EVENT_PATH=str(path)):
                for opt in [True,False]:
                    path.write_text(json.dumps(dict(inputs=dict(study='pullback_checkpoint',horizon=opt))))
                    self.assertEqual(rebuild.requested('pullback_checkpoint'),opt)
                    self.assertFalse(rebuild.requested('prospect'))
                with patch.dict(os.environ,GITHUB_EVENT_NAME='schedule'):
                    self.assertFalse(rebuild.requested('pullback_checkpoint'))

    def test_digest(self):
        with self.assertRaises(ValueError):
            decode(b'unrecognized model')

    @patch('swing_lab.pullback.checkpoint.decode')
    def test_idempotence_conflict_capacity(self,check):
        data = {}
        store = SimpleNamespace(assets={},read=lambda t,k:data.get(t,{}),
                                write=lambda t,k,p:data.update({t:p}))
        self.assertEqual(persist(store,'x',b'good'),'verified')
        self.assertEqual(persist(store,'x',b'good'),'preserved')
        with self.assertRaises(ValueError):
            persist(store,'x',b'other')
        data.clear()
        store.assets={str(x):x for x in range(990)}
        with self.assertRaises(ValueError):
            persist(store,'x',b'good')

    def test_asof(self):
        db = quotes()
        db.dates = [str(x).replace('-','') for x in np.arange('2026-01-01','2026-04-12',dtype='datetime64[D]')]
        db.tape[67:70,C] = [125,122,118]
        fake = SimpleNamespace(cutoff=20251230,predict=lambda x,seq:(x,seq,None))
        a = score_day(db,fake,db.dates[69])
        db.tape[70:,C] *= 99
        b = score_day(db,fake,db.dates[69])
        self.assertEqual(a[0].tolist(),[69])
        for x,y in zip(a[:3],b[:3]):
            np.testing.assert_array_equal(x,y)
        self.assertEqual(len(score_day(db,fake,db.dates[60])[0]),0)
        with self.assertRaises(ValueError):
            score_day(db,fake,'20110103')
