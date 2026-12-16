import csv
import io
import unittest
import clean
from .scorejoint import pairs,ADD,ROUTES
from .score_readiness import check,market_values


class JointTest(unittest.TestCase):
    def test_amount_uses_value(self):
        a=(0,b'000001')
        b=(1,b'000002')
        row={a:(3000000000,1000000,2900,2800,3100),b:(2900000000,1000000,3100,2700,3200)}
        out=check([row]*21,[a,b])
        self.assertEqual(out['reported'],2)
        self.assertEqual(out['passValue'],1)
        self.assertEqual(out['passProxy'],1)
        self.assertEqual(out['same'],0)
        self.assertEqual(out['within'],2)
        self.assertEqual(check([{}]+[row]*20,[a,b])['passValue'],0)
        with self.assertRaises(ValueError):check([row]*20,[a,b])

    def test_column_ids(self):
        b=io.StringIO()
        w=csv.writer(b)
        w.writerow(clean.COLUMNS)
        row=['20261214','KOSDAQ','000001','name','99','102','90','100','1000','99990']
        w.writerow(row)
        values=market_values(b.getvalue().encode())
        self.assertEqual(values[(1,b'000001')],(99990,1000,100,90,102))
        w.writerow(row)
        with self.assertRaises(ValueError):market_values(b.getvalue().encode())

    def test_unique_pairs(self):
        keys=[r+'.'+s for r in ROUTES for s in ADD]
        p=pairs(keys)
        self.assertEqual(len(set(p)),len(p))
        self.assertTrue(all(a!=b for a,b in p))
        for r in ROUTES:self.assertIn((r+'.liquid',r+'.base'),p)
        self.assertIn(('zoneWait.liquid','standard.liquid'),p)
