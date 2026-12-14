"""Read public listing snapshots as plain CSV, pinned to prior commits. No authentication."""
import csv
import hashlib
import io
import json
import urllib.request
import re

SOURCES=[{"key":"e7b4e7596c884191852f50f15d83a66a1a08e633","repo":"kiworkshop/snowball","p":"src/main/resources/KOSPI.csv","date":"2020-11-12T09:46:26Z","sha":"ef8d2d6d4fcdf86726e4f6f1f3c69e6a88129ab3"},{"key":"e7b4e7596c884191852f50f15d83a66a1a08e633","repo":"kiworkshop/snowball","p":"src/main/resources/KOSDAQ.csv","date":"2020-11-12T09:46:26Z","sha":"d7f1dfab20d4e890a5c78b14e43e0a35e7d4098b"},{"key":"753210adc08f86278a6c0437809cd0b7624459d4","repo":"ee-juni/stock-predict-lstm","p":"__dump__/kospi.csv","date":"2022-03-23T06:19:58Z","sha":"dfaddaad905dbdfe75401f2c790d66c4fc16a6a0"},{"key":"6d094f782568a779e95d31a533b7f82057504b62","repo":"jullee96/getKosdaqBizList","p":"kosdaqList.csv","date":"2022-09-05T14:07:49Z","sha":"8977974e7267194cdf7cb2f83f49f4a25dc27d16"},{"key":"e2c7c3a5cad76461ee3ce70d380f85bf5f8d3a91","repo":"Biz-Insight/Biz-Insight","p":"data/company_info.csv","date":"2023-07-28T05:59:04Z","sha":"812fd969ebd639841cd5527096ad9f0a71022c65"},{"key":"845eb918ca274b7d5955fd87d4af6fe8ee38b683","repo":"leechanhoe/Stock-Prediction-Project","p":"차트이미지를_활용한_CNN/data/kosdaq.csv","date":"2024-09-03T07:38:27Z","sha":"d89ab624c1404196c2098113afb15585ca83ac37"},{"key":"9cc1328717ecc9189b9c80d379a14ed59200765f","repo":"pinata0/Python-ACNPModel","p":"krx_company_list.csv","date":"2025-05-07T05:12:18Z","sha":"190e51eba7ac360a71b892c4084bf59f09729caa"},{"key":"a17e12f9ecaec282923811a15ada3da9a56eac77","repo":"FinanceData/fdr_krx_data_cache","p":"data/listing/desc/2026-03-11.csv","date":"2026-03-11T10:40:47Z","sha":"15e7b17e3ed72e6cc8ead4423f1272f2e53bdcd4"}]

def download(source):
    url='https://raw.githubusercontent.com/'+source['repo']+'/'+source['key']+'/'+urllib.parse.quote(source['p'])
    with urllib.request.urlopen(url,timeout=25) as res:
        blob=res.read(1500000)
    if hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()!=source['sha']:
        raise ValueError('snapshot integrity')
    return parse_snapshot(blob)

def parse_snapshot(blob):
    # FDR's Sector is the listing division, often empty on KOSPI.
    # Industry is the counterpart of 업종 in the historical Korean snapshots.
    data=csv.DictReader(io.StringIO(blob.decode('utf-8-sig')))
    if not {'업종','Industry'}.intersection(data.fieldnames or []):
        raise ValueError('industry column missing')
    out={}
    for row in data:
        key=str(row.get('종목코드') or row.get('Code') or '').strip().zfill(6)
        label=str(row.get('업종') or row.get('Industry') or '').strip()
        name=str(row.get('회사명') or row.get('Name') or '').strip()
        if re.fullmatch('[0-9A-Z]{6}',key) and 1<len(label)<120 and name:
            out[key]=[name,label]
    if len({item[1] for item in out.values()})<50:
        raise ValueError('unexpected industry concentration')
    if len(out)<600:
        raise ValueError('short snapshot')
    return out

if __name__=='__main__':
    import time
    snapshots={}
    for start,idx in [('20201201',[0,1]),('20221004',[2,3]),('20241002',[4,5]),('20250602',[6]),('20260401',[7])]:
        tmp={}
        for i in idx:
            assert start>SOURCES[i]['date'][:10].replace('-','')
            for attempt in range(3):
                try:
                    tmp.update(download(SOURCES[i]))
                    break
                except Exception as exc:
                    print('SECTOR_READ',i,type(exc).__name__)
                    time.sleep(2)
        if len(tmp)>1800:
            snapshots[start]=tmp
            print('SECTOR_SNAPSHOT',start,len(tmp),len({v[1] for v in tmp.values()}))
    if not snapshots:
        raise ValueError('no historical industry lists')
    with open('industries.json','w') as f:
        json.dump(snapshots,f)
