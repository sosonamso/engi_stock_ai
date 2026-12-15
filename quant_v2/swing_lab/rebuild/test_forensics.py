import unittest
import numpy as np
from .test_frozen import mock_panel
from .frozen import portfolios
from .book import replay,TESTS
from .forensics import reconcile_parts,worst_span


class TestForensics(unittest.TestCase):
    def test_only_original_path(self):
        db,scores=mock_panel()
        st,_,books=portfolios(db,scores,full=False)
        for k,v in books.items():
            for name in ('std','strict'):
                r=replay(db,v,(120,239),TESTS[name])
                old=r.nav.copy()
                pnl,age,exposure,gaps,groups=reconcile_parts(db,st,r,k,name)
                a,b=worst_span(r.nav)
                self.assertAlmostEqual(pnl[a:b].sum()/r.nav[a]*100,r.metrics()['dd'])
                self.assertAlmostEqual(pnl.sum()/r.nav[0]*100,r.metrics()['total'])
                self.assertEqual(sum(x['n'] for x in groups.values()),len(r.trades))
                np.testing.assert_array_equal(r.nav,old)
                self.assertGreater(len(gaps),0)
                self.assertEqual(len(age),len(exposure))

    def test_first_and_final(self):
        self.assertEqual(worst_span(np.array([1.,.9,.8])),(0,2))
        self.assertEqual(worst_span(np.array([1.,1.5,1.,1.2,1.45])),(1,2))
