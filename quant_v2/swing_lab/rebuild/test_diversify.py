import unittest
import numpy as np
from .test_frozen import mock_panel
from .diversify import downturns,choose,prepare,companion,PRIMARY


class TestDiversify(unittest.TestCase):
    def test_history_only_and_rank_tiers(self):
        db,z=mock_panel()
        group=list(range(88*129,88*129+30))
        m=downturns(db,129,group)
        db.tape[db.lut[130:,:],2]*=2
        np.testing.assert_array_equal(downturns(db,129,group),m)
        self.assertEqual(choose(np.eye(30)),list(range(0,30,3)))
        a=np.eye(30)
        a[3,0],a[4,0],a[5,0]=.6,.7,.1
        self.assertEqual(choose(a)[:2],[0,5])
        x=choose(m)
        self.assertEqual([i//3 for i in x],list(range(10)))

    def test_exclude_all_future_data_and_wait(self):
        db,z=mock_panel()
        db.year[180:]=2024
        with self.assertRaises(AssertionError):prepare(db,z)
        db.year[180:]=2023
        w,books=prepare(db,z)
        pair=companion(db,w,np.random.default_rng(6))
        for i,row in enumerate(books[PRIMARY].orders):
            self.assertEqual(bool(row),bool(books['B'].orders[i]))
            self.assertEqual(bool(pair.orders[i]),bool(row))
            if not row:continue
            self.assertEqual(row[0],w[i][0])
            self.assertEqual(pair.orders[i][0],w[i][0])
            self.assertEqual(len(set(row)),10)
            for j,k in enumerate(row):
                self.assertEqual(w[i].index(k)//3,j)
                self.assertLessEqual(books[PRIMARY].cap(k)*db.stops[k],.008000001)
