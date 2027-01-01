"""Only the validated fixed-size encrypted envelope may go to this one public path."""
import base64
import json
import hashlib
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

URL = 'https://api.github.com/repos/sosonamso/engi_stock_ai/contents/b-latest.json'


LENGTH = {'engistock.b.1': 24576, 'engistock.b.2': 262144}


SWING = os.environ.get('ENGI_REPORT') == 'swing'
CHART = os.environ.get('ENGI_REPORT') == 'chart'
FORWARD = os.environ.get('ENGI_REPORT') == 'forward'
JOINT = os.environ.get('ENGI_REPORT') == 'joint'
PATTERN = os.environ.get('ENGI_REPORT') == 'pattern'
if PATTERN:
    URL = URL.replace('b-latest.json','pattern-latest.json')
    LENGTH = {'engistock.pattern.1':524288,'engistock.pattern.2':524288}
if JOINT:
    URL = URL.replace('b-latest.json','joint-latest.json')
    LENGTH = {'engistock.joint.1':262144,'engistock.joint.2':262144,'engistock.joint.3':262144}
if FORWARD:
    URL = URL.replace('b-latest.json','forward-latest.json')
    LENGTH = {f'engistock.forward.{n}':262144 for n in range(1,5)}
if CHART:
    URL = URL.replace('b-latest.json','chart-latest.json')
    LENGTH = {'engistock.chart.1':5500000,'engistock.chart.2':5500000}
if SWING:
    URL = URL.replace('b-latest.json','swing-latest.json')
    LENGTH = {'engistock.swing.1':700000}


def validate(raw):
    data = json.loads(raw)
    if (set(data) != {'version', 'date', 'recipient', 'packet'} or data['version'] not in LENGTH
            or not re.fullmatch(r'20\d{6}', data['date'])
            or not re.fullmatch('[0-9a-f]{64}', data['recipient'])
            or len(base64.b64decode(data['packet'], validate=True)) != 384+12+LENGTH[data['version']]+16):
        raise ValueError('invalid envelope')
    return data


def api(body=None):
    req = Request(URL + ('?ref=main' if body is None else ''),
                  data=json.dumps(body).encode() if body else None,
                  method='PUT' if body else 'GET',
                  headers={'Authorization': 'Bearer '+os.environ['GH_TOKEN'],
                           'Accept': 'application/vnd.github.raw+json' if CHART and body is None else 'application/vnd.github+json', 'Content-Type': 'application/json'})
    try:
        with urlopen(req, timeout=30) as res:
            if CHART and body is None:
                raw=res.read()
                sha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
                return dict(sha=sha,content=base64.b64encode(raw))
            return json.load(res)
    except HTTPError as err:
        if not body and err.code == 404:
            return None
        raise


def publish(raw):
    new = validate(raw)
    body = dict(branch='main', message=('Refresh encrypted pattern watch ' if PATTERN else 'Refresh encrypted joint watch ' if JOINT else 'Refresh encrypted forward ledger ' if FORWARD else 'Refresh encrypted charts ' if CHART else 'Refresh encrypted swing dashboard ' if SWING else 'Refresh encrypted B watchlist ')+new['date'],
                content=base64.b64encode(raw).decode('ascii'))
    for i in range(4):
        try:
            current = api()
            if current:
                old = validate(base64.b64decode(current['content']))
                # Each new date starts afresh. On a same-date retry, retain all
                # already-published optional journals (bit 0 comparison, bit 1 M).
                if old['date'] > new['date']:
                    raise ValueError('refuse regression')
                if FORWARD and old['date']==new['date']:
                    prev = int(old['version'].split('.')[-1])-1
                    curr = int(new['version'].split('.')[-1])-1
                    if prev & ~curr:
                        print('FORWARD_PRESERVED',old['date'])
                        return
                elif not FORWARD and old['version'] > new['version']:
                    raise ValueError('refuse regression')
                if all(old[k] == new[k] for k in ('version','date','recipient')):
                    print('B_CURRENT', new['date'])
                    return
                body['sha'] = current['sha']
            result = api(body)
            if result['content']['path'] != URL.split('/')[-1]:
                raise ValueError('unexpected result')
            print('B_PUBLISHED', new['date'], flush=True)
            return
        except HTTPError as err:
            if i == 3 or err.code not in (409, 429, 500, 502, 503, 504):
                raise
        except OSError:
            if i == 3:
                raise
        time.sleep(3*(i+1))


if __name__ == '__main__':
    try:
        path = Path(os.environ['B_OUTPUT'])
        if path.exists():
            publish(path.read_bytes())
        else:
            print('B_NO_NEW_SESSION')
    except Exception as e:
        print('B_PUBLISH_FAILED', type(e).__name__, getattr(e, 'code', ''))
        sys.exit(1)
