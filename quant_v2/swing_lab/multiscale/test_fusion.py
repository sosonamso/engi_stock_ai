import unittest
from unittest.mock import patch
import numpy as np
from .test_calendar import demo,sample
from . import fusion
from ..lead.overlay import reserve
from ..pullback.book import instructions
from ..pullback.outcomes import play


class Combined(unittest.TestCase):
    def test_positions(self):
        db=demo(12,575)
        a=sample(db)
        e=a.subset((a.sid==11)&(a.t%9==0))
        orders=[db.lut[t,:8].tolist() for t in range(db.days)]
        flags=np.ones(len(e),bool)
        scores=np.zeros(len(e))
        picks=instructions(db,e,flags,scores)
        z=play(db,e,fusion.TIME)
        r,s=reserve(db,(270,565),orders,e,picks,fusion.TIME,z)
        self.assertTrue(s['pulls']>=12)
        self.assertLess(r.exposure.max(),1.000001)
        selection={'join':flags,'addImage':flags,'split':flags,'reference':flags,'core':flags,'addWeek':np.arange(len(e))%2==0}
        with patch.object(fusion,'emit') as log,patch.object(fusion,'contrast'):
            fusion.corebooks(db,orders,e,scores,selection,'prior',(270,565),'test')
            r=[v.kwargs for v in log.call_args_list if v.args[0]=='mxLedger']
            self.assertEqual(len(r),29)
            self.assertEqual(r[0]['pulls'],0)
            self.assertEqual(r[1]['pulls'],0)
            self.assertEqual(r[2]['pulls'],s['pulls'])
