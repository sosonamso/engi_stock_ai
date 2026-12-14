"""Synthetic checks. No stock data, recipient files or network calls needed."""
import base64
import datetime as dt
import json
import unittest
from unittest.mock import patch
import numpy as np
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import b_web as b
import b_publish as pub


class BTests(unittest.TestCase):
    def setUp(self):
        self.keys = [(i%2,str(i).zfill(6).encode()) for i in range(120)]
        self.p = {k:('a',100.,101.,102.,98.,100) for k in self.keys}
        self.names = {k:'demo' for k in self.keys}
        self.x = np.random.default_rng(4321).normal(size=(120,50))
        self.x[:,32] = .03
        self.x[:,20] = [-.01]*60 + [.01]*60

    def frame(self, day):
        return day, self.p.copy(), self.keys, self.x, None

    def test_signal(self):
        w = np.ones(250)
        frame = self.frame('20261211')
        row = b.rank(frame, self.names, w)
        self.assertTrue(row['allow'])
        self.assertEqual(row['entry'], '20261214')
        self.assertEqual(len(row['stocks']), 10)
        self.assertEqual(row['stocks'][0]['stop'], .06)
        self.x[60,20] = 0
        self.assertFalse(b.rank(frame, self.names, w)['allow'])
        self.x[0,0] = np.nan
        with self.assertRaises(ValueError):
            b.rank(frame, self.names, w)
        self.assertEqual(b.next_open('20261230'),'20270104')
        self.assertEqual(b.next_open('20261224'),'20261228')

    def test_replay(self):
        days = list(reversed(list(b.collect.dates('20251101','20260107'))))
        stream = [(self.frame(d),self.names) for d in days if d not in b.collect.CLOSED]
        q = [z[0] for z in stream[:21]]
        q[2][1][self.keys[1]] = ('a',100.,115.,116.,99.,100.)
        q[3][1][self.keys[2]] = ('a',100.,93.,101.,91.,100.)
        q[4][1][self.keys[3]] = None
        mask, outcome = b.outcomes(q)
        self.assertFalse(mask[3])
        q[4][1][self.keys[3]] = self.p[self.keys[3]]
        np.testing.assert_allclose(outcome[:3], [.01,.15,-.105])
        model = b.fit(iter(stream), '2026')
        self.assertEqual(model['last'],'20251230')
        stream[-1][0][1][self.keys[1]] = None
        self.assertEqual(b.fit(iter(stream), '2026'), model)

    @patch("builtins.print")
    def test_private_publication(self, _test_messages):
        key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        obj = {'secret':'not-in-feed'}
        report = dict(version=b.VERSION, recipient='b'*64, date='20261211',
                      packet=b.seal(obj, key.public_key()))
        data = b.encode(report)
        self.assertNotIn(b'not-in-feed', data)
        self.assertEqual(pub.validate(data), report)
        packet=base64.b64decode(report['packet'])
        alg=b.hashes.SHA256()
        aes=key.decrypt(packet[:384], b.padding.OAEP(mgf=b.padding.MGF1(alg),algorithm=alg,label=None))
        self.assertEqual(json.loads(AESGCM(aes).decrypt(packet[384:396],packet[396:],b.AAD)),obj)
        with self.assertRaises(ValueError):
            pub.validate(b.encode({**report,**obj}))
        mockfile = dict(content=base64.b64encode(data).decode(), sha='abc')
        with patch.object(pub,'api',return_value=mockfile) as mocked:
            pub.publish(data)
            self.assertEqual(mocked.call_count,1)
            with self.assertRaises(ValueError):
                pub.publish(b.encode({**report, 'date':'20261210'}))
        with patch.object(pub,'api',side_effect=[mockfile,dict(content=dict(path='b-latest.json'))]) as mocked:
            pub.publish(b.encode({**report, 'date':'20261214'}))
            self.assertEqual(mocked.call_args.args[0]['sha'],'abc')


if __name__ == '__main__':
    unittest.main()
