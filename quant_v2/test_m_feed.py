"""Offline M attachment and publication checks. Never contact a repository."""
import base64
import copy
import datetime as dt
import gzip
import importlib.util
import json
import os
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np

import forward as f
from test_m_candidates import fixture
from test_m_paper import Store


def publisher():
    # Load the real forward-envelope settings without changing B or chart tests.
    spec = importlib.util.find_spec('b_publish')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, {'ENGI_REPORT':'forward'}):
        spec.loader.exec_module(module)
    return module


def unpack(key, packet):
    data = base64.b64decode(packet, validate=True)
    aes = key.decrypt(data[:384], padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),
                                              algorithm=hashes.SHA256(), label=None))
    raw = AESGCM(aes).decrypt(data[384:396],data[396:],f.AAD)
    return json.loads(gzip.decompress(raw[4:4+int.from_bytes(raw[:4],'big')]))


class Feed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537,key_size=3072)

    def setUp(self):
        self.frames = fixture(10)
        for i in (-1,-2):
            (d,px,keys,_,_), names = self.frames[i]
            self.frames[i] = ((d,px,keys,np.ones((len(keys),50)),None),names)
        day = self.frames[-1][0][0]
        codes = [k[1].decode() for k in keys]
        obj = dict(latest=dict(date=day,entry=f.b.next_open(day),timely=True,above=10,
                               total=10,allow=True,stocks=[dict(code=c) for c in codes]),
                   dates=[self.frames[-2][0][0],day],
                   stocks={c:[20500,[j+1,[50],.08],None,[]] for j,c in enumerate(codes)})
        self.clock = dt.datetime.strptime(day,'%Y%m%d').replace(hour=19,tzinfo=f.b.collect.KST)
        self.state = f.new()
        self.state['next'] = f.signal(obj,self.frames[-1][0],names,self.frames[-2][0],self.clock)
        self.store = Store()

    def test_m_with_and_without_comparison(self):
        with patch.object(f.b.collect,'today',return_value=self.clock), \
                patch.object(f.b,'latest_frames',return_value=(self.frames,[],{})):
            for comparison in (False,True):
                state = copy.deepcopy(self.state)
                if comparison:
                    state.update(comparison={'example':True},version='engistock.forward.2')
                original = copy.deepcopy(state)
                version, packet = f.sealed_report(self.store,'',state,self.key.public_key())
                self.assertEqual(version,'engistock.forward.4' if comparison else 'engistock.forward.3')
                self.assertEqual(len(packet),350076)
                decoded = unpack(self.key,packet)
                self.assertEqual(decoded['version'],version)
                self.assertEqual('comparison' in decoded,comparison)
                self.assertEqual(decoded['next'],original['next'])
                self.assertEqual(len(decoded['m']['next']['items']),10)
                self.assertTrue(decoded['m']['next']['timely'])
                self.assertNotIn('seed',decoded['m']['next'])
                self.assertEqual(state,original)
            self.assertEqual(len(self.store.assets),1)

    def test_m_unavailable_keeps_encrypted_original(self):
        with patch.object(f.b,'latest_frames',side_effect=ValueError('fixture')):
            for comparison in (False,True):
                state = copy.deepcopy(self.state)
                if comparison:
                    state.update(comparison={'example':True},version='engistock.forward.2')
                version,packet = f.sealed_report(self.store,'',state,self.key.public_key())
                self.assertEqual(version,state['version'])
                self.assertEqual(unpack(self.key,packet),state)
        self.assertEqual(len(self.store.assets),0)


class Publication(unittest.TestCase):
    def transition(self, old, new, write, old_day='20261221', new_day='20261221'):
        module = publisher()
        self.assertTrue(module.URL.endswith('/forward-latest.json'))
        def envelope(v,day):
            return json.dumps(dict(version=f'engistock.forward.{v}',date=day,recipient='f'*64,
                              packet=base64.b64encode(bytes(384+12+262144+16)).decode())).encode()
        incoming = envelope(new,new_day)
        old_data = dict(sha='old',content=base64.b64encode(envelope(old,old_day)))
        uploaded = dict(content=dict(path='forward-latest.json'))
        with patch.object(module,'urlopen',side_effect=AssertionError('network disabled')), \
                patch.object(module,'api',side_effect=[old_data,uploaded]) as api:
            module.publish(incoming)
            self.assertEqual(api.call_count,2 if write else 1)
            if write:
                body = api.call_args.args[0]
                self.assertEqual(body['sha'],'old')
                self.assertEqual(base64.b64decode(body['content']),incoming)

    def test_preserve_same_date_journals(self):
        for v1,v2 in [(2,3),(3,2),(4,3),(4,2),(3,1),(4,4)]:
            with self.subTest(old=v1,new=v2):
                self.transition(v1,v2,False)

    def test_allow_superset_same_date(self):
        for old,new in [(1,3),(2,4),(3,4)]:
            with self.subTest(old=old,new=new):
                self.transition(old,new,True)

    def test_accept_new_date_and_reject_past(self):
        for v in (1,2,3):
            self.transition(4,v,True,new_day='20261222')
        with self.assertRaisesRegex(ValueError,'regression'):
            self.transition(1,4,False,new_day='20261218')


if __name__ == '__main__':
    unittest.main()
