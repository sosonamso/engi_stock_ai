"""Restricted relay for a single, already-encrypted dashboard packet."""
import base64
import datetime
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, HTTPRedirectHandler, Request

REPO = 'sosonamso/engi_stock_ai'
API = 'https://api.github.com/repos/'
SOURCE = API + 'sosonamso/engi_stock_research/contents/sealed/sector.json?ref=main'
TARGET = 'sector-latest.json'
URL = API + REPO + '/contents/' + TARGET
RECIPIENT = 'f0eddbaa09804d92d78f49062dc98f6b32e41335ef22b44a09361632785c3cb7'

def encode(d):
    return json.dumps(d, separators=(',', ':'), allow_nan=False).encode('ascii')

def validate(raw):
    if len(raw) > 940000:
        raise ValueError('length')
    obj = json.loads(raw)
    day = obj['date']
    if not re.fullmatch('20[0-9]{6}', day):
        raise ValueError('date')
    datetime.datetime.strptime(day, '%Y%m%d')
    packet = base64.b64decode(obj['packet'], validate=True)
    if len(packet) != 700412:
        raise ValueError('size')
    safe = dict(version='engistock.sector.1', date=day, recipient=RECIPIENT,
                packet=base64.b64encode(packet).decode('ascii'))
    if encode(safe) != raw:
        raise ValueError('invalid envelope')
    return safe

class Direct(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('redirect')

def request(url, body=None):
    private = url == SOURCE
    if private and body is not None:
        raise ValueError('read only')
    if url not in (SOURCE, URL, URL+'?ref=main'):
        raise ValueError('destination')
    token = os.environ['ENGI_RESEARCH_TOKEN' if private else 'GH_TOKEN']
    if not token:
        raise ValueError('access')
    headers = {'Authorization': 'Bearer '+token, 'Content-Type': 'application/json',
               'Accept':'application/vnd.github.raw+json' if private else 'application/vnd.github+json'}
    req = Request(url, headers=headers, method='PUT' if body else 'GET', data=encode(body) if body else None)
    for attempt in range(3):
        try:
            with build_opener(Direct()).open(req, timeout=40) as response:
                raw = response.read(940001 if private else 1450000)
            return raw if private else json.loads(raw)
        except (URLError,TimeoutError) as error:
            if body or attempt==2 or (isinstance(error,HTTPError) and error.code<500):
                raise
            time.sleep(3*(attempt+1))

def current():
    try:
        doc = request(URL+'?ref=main')
    except HTTPError as error:
        if error.code == 404:
            return None, None
        raise
    if doc['path'] != TARGET or doc['type'] != 'file' or doc['encoding'] != 'base64':
        raise ValueError('unexpected object')
    return doc['sha'], validate(base64.b64decode(doc['content']))

def publish(item):
    sha, old = current()
    if old:
        if old['date'] > item['date']:
            raise ValueError('date regression')
        if old['date'] == item['date']:
            if old != item:
                raise ValueError('same-day conflict')
            print('SECTOR_CURRENT', old['date'])
            return
    body = dict(branch='main', message='Refresh encrypted sector view '+item['date'],
                content=base64.b64encode(encode(item)).decode('ascii'))
    if sha:
        body['sha'] = sha
    sent = request(URL, body)['content']
    check, packet = current()
    if sent['path'] != TARGET or sent['sha'] != check or packet != item:
        raise ValueError('readback')
    print('SECTOR_VERIFIED', item['date'])

def main():
    if os.environ.get('GITHUB_REPOSITORY') != REPO or os.environ.get('GITHUB_REF') != 'refs/heads/main':
        raise ValueError('context')
    path = Path(os.environ['RUNNER_TEMP'])/'sector-ready.json'
    if sys.argv[1:] == ['read']:
        obj = validate(request(SOURCE))
        with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), 'wb') as f:
            f.write(encode(obj))
        print('SECTOR_RECEIVED', obj['date'])
    elif sys.argv[1:] == ['write']:
        publish(validate(path.read_bytes()))
    else:
        raise ValueError('mode')

if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print('SECTOR_FAILED', type(error).__name__, getattr(error, 'code', ''))
        sys.exit(1)
