"""Seal trained parameters only. Never publish or save the OHLC and prediction matrices."""
from pathlib import Path
import hashlib,os,json,sys
from vault import Draft

def run():
    k=os.environ['KRX_TOKEN'].strip()
    if not k:
        raise ValueError('key')
    model_dir=Path('final')
    names={'logit_C.json','logit_D.json','xgb_D.ubj','lgb_D.txt','cat_D.cbm'}
    if {p.name for p in model_dir.iterdir()}!=names:
        raise ValueError('files')
    files={n:(model_dir/n).read_bytes() for n in names}
    if max(map(len,files.values()))>10_000_000:
        raise ValueError('size')
    files['info.json']=json.dumps(dict(asof='20261211',order=['timeout','target','stop'],
                   C=[.10,.05,10],D=[.15,.07,20],source=os.environ['GITHUB_SHA'])).encode()
    label='swingv1_20261211_'+os.environ['GITHUB_RUN_ID']
    store=Draft()
    if not store.read(label,k):
        store.write(label,k,files)
    data=store.read(label,k)
    if data!=files:
        raise ValueError('restore')
    print('SWING_SEALED',label,len(names),flush=True)

if __name__=='__main__':
    try:
        run()
    except Exception as e:
        print('SEAL_FAILED',type(e).__name__)
        sys.exit(1)
