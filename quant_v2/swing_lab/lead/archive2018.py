"""Verify two historical public files, use only identity and industry.

Source published 2018-02-21. No account, price or private data access.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

REVISION = 'c0cd860c0a257ad9e4e1f24bfb2c5d4f495321ab'
SOURCES = {
    'kospi.csv': ('2815ab025600d9d48c1e5e7d7f6b98e1f697a821',776),
    'kosdaq.csv': ('bb197192a8956c7bd5f2175a7bfde1687097c359',1268),
}


def verified(body,sha,n):
    if hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()!=sha:
        raise ValueError('vintage blob mismatch')
    result = {}
    for r in csv.DictReader(io.StringIO(body.decode('utf-8-sig'))):
        code,name,sector = [r[k].strip() for k in ('종목코드','기업명','업종')]
        if not (len(code)==6 and code.isnumeric() and name and sector) or code in result:
            raise ValueError('reference identity')
        result[code] = (name,sector)
    if len(result)!=n:
        raise ValueError('vintage size')
    return result


def run():
    path = Path('industries.json')
    books = json.loads(path.read_text())
    if not all(d>'20181130' for d in books) or len(books)<5:
        raise ValueError('incomplete benchmark history')
    result = {}
    for p,(sha,n) in SOURCES.items():
        url = f'https://raw.githubusercontent.com/kh-kim/korea_stock_market_crawler/{REVISION}/{p}'
        with urllib.request.urlopen(url,timeout=45) as req:
            data = req.read(900000)
        items = verified(data,sha,n)
        if result.keys() & items.keys():
            raise ValueError('overlapping membership')
        result.update(items)
    books['20180301'] = result
    path.write_text(json.dumps(books))
    Path('lead_public.json').write_text('{}')
    print('LABROW ldVintage',json.dumps(dict(n=len(result),sectors=len({s for _,s in result.values()}))))


if __name__=='__main__':
    run()
