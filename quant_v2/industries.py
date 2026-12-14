"""Public, dated WICS industry snapshots. No secrets or stock data sent."""
import json
import re
import time
import urllib.request
import urllib.error

from collect import CLOSED,dates

def read_one(day,code):
    url=f'https://www.wiseindex.com/Index/GetIndexComponets?ceil_yn=0&dt={day}&sec_cd={code}'
    with urllib.request.urlopen(url,timeout=12) as response:
        body=json.loads(response.read(4_000_000))
    rows=body['list']
    if not rows:
        print('EMPTY',day,code)
        return {}
    if not all(str(x.get('TRD_DT','')).replace('-','')==day and re.fullmatch(r'[0-9A-Za-z]{6}',str(x.get('CMP_CD',''))) for x in rows):
        print('DATE_UNVERIFIED',day,code)
        return {}
    return {x['CMP_CD']:code for x in rows}

def cutoff(year):
    return next(d for d in dates(str(year-1)+'1201',str(year-1)+'1231') if d not in CLOSED)

def mapping(years,probe=False):
    result={}
    for yr in years:
        day=cutoff(yr)
        m={}
        try:
            for c in ([45] if probe else range(10,60,5)):
                data=read_one(day,'G'+str(c))
                time.sleep(.6)
                if not data or m.keys()&data.keys():
                    break
                m.update(data)
        except urllib.error.HTTPError as e:
            print('INDUSTRY_HTTP',e.code)
            if e.code in (401,403,429):
                break
        except Exception as e:
            print('INDUSTRY_UNAVAILABLE',type(e).__name__,flush=True)
            break
        print('SECTOR_COUNTS',day,len(m),len(set(m.values())),flush=True)
        if len(set(m.values()))==10 and len(m)>=900:
            result[str(yr)]=m
    return result

if __name__=='__main__':
    import sys
    if '--probe' in sys.argv:
        mapping([2026,2019,2022],True)
    else:
        with open('industries.json','w') as f:
            json.dump(mapping(range(2019,2027)),f)
