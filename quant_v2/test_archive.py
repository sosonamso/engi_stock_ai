"""No network, no credentials, two markets, one holiday and two trading days."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from cryptography.exceptions import InvalidTag
import archive
import restore
import vault


class Memory(vault.Draft):
    def __init__(self):
        self.assets = {}
        self.rid = '123'
        self.data = {}

    def request(self, path, data=None, *, upload=False, binary=False):
        if upload:
            i = len(self.data) + 1
            self.data[i] = data
            return {'id':i}
        if binary:
            return self.data[int(path.split('/')[-1])]
        return {'draft':True}


class Sim:
    n = 0
    fail = 0

    def get(self, d, m):
        self.n += 1
        if self.fail == self.n:
            raise OSError()
        rows = [] if d == '20250101' else [
            dict(BAS_DD=d, ISU_CD=f'{i:06d}', ISU_NM='SAMPLE', TDD_OPNPRC='1000',
                 TDD_HGPRC='1100', TDD_LWPRC='900', TDD_CLSPRC='1050', ACC_TRDVOL='750',
                 ACC_TRDVAL='765000') for i in range(320)]
        return json.dumps({'OutBlock_1': rows}).encode()


class Tests(unittest.TestCase):
    def test_history(self):
        s, f = Memory(), Sim()

        def go(verify=False):
            return archive.run(s, f, 'fixture', verify, '20250101', '20250103')
        f.fail = 3
        with self.assertRaises(OSError):
            go()
        self.assertEqual(len(s.read('2025Q1','fixture')), 2)
        f.fail = 0
        self.assertEqual(go(), 0)
        self.assertEqual(f.n, 7)
        self.assertEqual(go(True), 0)
        self.assertEqual(f.n, 7)
        with self.assertRaises(InvalidTag):
            s.read('2025Q1','different')
        with tempfile.TemporaryDirectory() as tmp:
            restore.restore(s, "fixture", tmp, "20250101", "20250103")
            db = sqlite3.connect(Path(tmp)/"krx.sqlite")
            self.assertEqual(db.execute("select count(*) from prices").fetchone()[0],1280)
            db.close()
        self.assertNotIn(b'SAMPLE',s.data[2])
        s.data[2] = s.data[2][:-1]
        with self.assertRaises(ValueError):
            go(True)


if __name__ == '__main__':
    unittest.main()
