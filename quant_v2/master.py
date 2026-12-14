"""Optional KRX security classification. No fallback to today's list for older dates."""
import http.client
import json
import time

ENDPOINTS = {'KOSPI':'stk_isu_base_info', 'KOSDAQ':'ksq_isu_base_info'}


class Metadata:
    def __init__(self, key, limit=150):
        self.key, self.limit = key, limit
        self.disabled = set()
        self.calls = 0

    def get(self, day, market):
        if market in self.disabled or self.calls >= self.limit:
            return {}
        self.calls += 1
        time.sleep(0.55)
        conn = http.client.HTTPSConnection('data-dbg.krx.co.kr', timeout=20)
        try:
            conn.request('GET', '/svc/apis/sto/'+ENDPOINTS[market]+'?basDd='+day,
                         headers={'AUTH_KEY':self.key, 'Accept':'application/json'})
            response = conn.getresponse()
            body = response.read()
            if response.status == 429:
                raise RuntimeError('rate limit')
            if response.status in (401,403):
                self.disabled.add(market)
                print('METADATA_DENIED', market, response.status, flush=True)
                return {}
            if response.status != 200:
                print('METADATA_UNAVAILABLE', market, response.status, flush=True)
                return {}
            obj = json.loads(body.decode('utf-8-sig'))
            if str(obj.get('respCode')) in ('401','403'):
                self.disabled.add(market)
                print('METADATA_DENIED', market, flush=True)
                return {}
            if str(obj.get('respCode')) == '429':
                raise RuntimeError('rate limit')
            rows = obj.get('OutBlock_1') or []
            result = {}
            for r in rows:
                code = r['ISU_SRT_CD'].strip()
                if code in result:
                    return {}
                if str(r.get('LIST_DD','')).replace('-','').replace('/','') > day:
                    continue
                result[code] = (r['ISU_ABBRV'].strip(),r['KIND_STKCERT_TP_NM'].strip(),r['SECUGRP_NM'].strip())
            return result
        except (OSError, http.client.HTTPException, KeyError, ValueError, TypeError, AttributeError):
            print('METADATA_UNAVAILABLE',market,flush=True)
            return {}
        finally:
            conn.close()

    def snapshot(self, day, batches):
        res = {}
        for market, batch in batches.items():
            lookup = self.get(day, market)
            for r in batch:
                code, name = r['ISU_CD'].strip(), r['ISU_NM'].strip()
                info = lookup.get(code)
                if info and info[0] == name:
                    res[market+'/'+code] = info
        return res


def match(snapshot, batches):
    """Do not carry classifications through a name change or a missing day."""
    result = {}
    for m,batch in batches.items():
        for r in batch:
            k = m+'/'+r['ISU_CD'].strip()
            item = snapshot.get(k)
            if item and item[0] == r['ISU_NM'].strip():
                result[k] = item[1:]
    for k in snapshot.keys()-result.keys():
        del snapshot[k]
    return result
