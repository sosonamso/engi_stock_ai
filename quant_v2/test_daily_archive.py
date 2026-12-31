"""Synthetic pages only."""
import unittest
from unittest.mock import patch
import nh_daily_archive as a
def row(day,val,vol=100):
    return dict(bsop_date=day,cttr=val,acml_vol=vol)
class TestArchive(unittest.TestCase):
    def read(self,pages):
        with patch.object(a.window,'request',side_effect=pages):
            return a.encode(('KOSDAQ','',False),a.one(None,'000001'))
    def test_boundary_and_future(self):
        v=self.read([([row('20270104','105'),row(a.LAST,'80')],{'cts':'ab'},'more'),
                     ([row(a.FIRST,'55'),row('20220331','0'),row('20220330','25')],{'cts':'cd'},'more')])
        self.assertEqual(v['prior_checked'],2)
        self.assertEqual(v['state'],'range')
        self.assertEqual([r[0] for r in v['rows']],['20220330',a.FIRST,a.LAST])
    def test_conflict(self):
        v=self.read([([row(a.LAST,'80')],{'cts':'ab'},'more'),
                     ([row(a.LAST,'90'),row('20261229','0')],None,'end')])
        self.assertEqual([r[1] for r in v['rows']],['zero','conflict'])
    def test_repeat(self):
        v=self.read([([row(a.LAST,'90')],{'cts':'ab'},'more')]*2)
        self.assertEqual((v['state'],len(v['rows'])),('repeat',1))
    def test_new_or_halted(self):
        v=self.read([([row(a.LAST,'0',0),row('20261229','')],None,'end')])
        self.assertEqual([r[1] for r in v['rows']],['missing','inactive'])
