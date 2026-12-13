"""Owner's encrypted KRX snapshot. Never print API responses or publish a release."""
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

REPO = "sosonamso/engi_stock_ai"
API = "https://api.github.com/repos/" + REPO
TAG = "quant-v2-krx-archive-01"
MAGIC = b"ESKRX1"
CONTEXT = (REPO + "/" + TAG).encode()


def cipher(secret, salt):
    key = hashlib.scrypt(secret.encode(), salt=CONTEXT + salt, n=2**15,
                         r=8, p=1, maxmem=128 * 1024**2, dklen=32)
    return AESGCM(key)


def seal(secret, label, payload):
    salt, nonce = os.urandom(16), os.urandom(12)
    header = MAGIC + salt + nonce
    return header + cipher(secret, salt).encrypt(nonce, payload, header + label.encode())


def unseal(secret, label, blob):
    if not blob.startswith(MAGIC):
        raise ValueError("archive format")
    return cipher(secret, blob[6:22]).decrypt(blob[22:34], blob[34:], blob[:34] + label.encode())


def pack(rows):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path, body in sorted(rows.items()):
            z.writestr(path, body)
    return stream.getvalue()


def unpack(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        return {p: z.read(p) for p in z.namelist()}


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.get_method() != 'GET' or not newurl.startswith("https://"):
            raise ValueError("unexpected redirect")
        return urllib.request.Request(newurl)  # no authorization on signed downloads


class Draft:
    def __init__(self, create=False):
        releases = self.request('/releases?per_page=100')
        found = next((v for v in releases if v['tag_name'] == TAG), None)
        if not found and create:
            found = self.request('/releases', json.dumps(dict(
                tag_name=TAG, draft=True, name="PRIVATE • EngiStock KRX archive • DO NOT PUBLISH",
                body="Personal research. Encrypted snapshots. Keep draft. 한국거래소 통계정보."
            )).encode())
        if not found or not found['draft']:
            raise RuntimeError("private draft required")
        self.rid = str(int(found['id']))
        print("DRAFT_CONFIRMED", self.rid, flush=True)
        self.assets = {}
        for page in range(1, 11):
            assets = self.request(f'/releases/{self.rid}/assets?per_page=100&page={page}')
            for a in assets:
                if a['state'] == 'uploaded':
                    self.assets[a['name']] = int(a['id'])
            if len(assets) < 100:
                break

    def request(self, path, data=None, *, upload=False, binary=False):
        base = API.replace('api.github.com', 'uploads.github.com') if upload else API
        req = urllib.request.Request(base + path, data=data, headers={
            "Authorization": "Bearer " + os.environ["GH_TOKEN"],
            "Accept": "application/octet-stream" if binary else "application/vnd.github+json",
            "Content-Type": "application/octet-stream" if upload else "application/json",
        })
        for i in range(4):
            try:
                with urllib.request.build_opener(SafeRedirect()).open(req, timeout=100) as res:
                    return res.read() if binary else json.load(res)
            except urllib.error.HTTPError as err:
                print("STORAGE_HTTP", err.code, flush=True)
                if err.code < 500 or data is not None or i == 3:
                    raise
            except OSError:
                if data is not None or i == 3:
                    raise
            time.sleep(3 * (i+1))

    def read(self, label, secret):
        matches = sorted(n for n in self.assets if n.startswith(label + '-') and n.endswith('.es1'))
        if not matches:
            return {}
        name = matches[-1]
        blob = self.request('/releases/assets/' + str(self.assets[name]), binary=True)
        if hashlib.sha256(blob).hexdigest() != name.split('-')[-1][:-4]:
            raise ValueError("remote checksum")
        return unpack(unseal(secret, label, blob))

    def write(self, label, secret, rows):
        if not self.request('/releases/' + self.rid)['draft']:
            raise RuntimeError("draft required")
        blob = seal(secret, label, pack(rows))
        name = f"{label}-{time.time_ns()}-{hashlib.sha256(blob).hexdigest()}.es1"
        a = self.request(f'/releases/{self.rid}/assets?name={name}', blob, upload=True)
        self.assets[name] = int(a['id'])
        if self.read(label, secret) != rows:
            raise ValueError("remote restore mismatch")
