"""Read a pinned private adapter into the runner's ephemeral directory only."""
import hashlib
import os
from pathlib import Path
import shutil
from urllib.request import Request, build_opener, HTTPRedirectHandler

COMMIT='834a0bc4751bcbf98c17e196c654279179be66e0'
FILES={
    'b.npz':'96361b41ead1557e9633763f117ff37443398344a2fbeeb563a07dcd5abb9a67',
    'c.npz':'7d675e448c2edf9f2cdc37c509c1ae80650c22e625e5f683db44f88eef83596b',
    'pattern_book.py':'4a7179dd211a9ddb2dfcfbb1b2f56b2fd5498e540cd54feb10e0f00d691f1075',
    'pattern_feed.py':'884b774d37e017402f50aa77d87b788d33bc380e735b7dca22b87bba30f34fac',
    'pattern_scan.py':'e46aeb3dc048861210719fa4cf1429a76f99ae0a2e58e17346a09575cc9a3608',
    'test_pattern.py':'aeadcd26a617f245c338bb4c89cff1ed6dc39ba57fab360b08fccd5129cba831',
    'w.npz':'036721d6d16355c1c460a3152cbc924063e1c8e68d6367cf3136f4fec27bf08c',
}
BASE='https://api.github.com/repos/sosonamso/engi_stock_research/contents/daily_pattern/'

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('unexpected redirect')

def fetch(name,token):
    request=Request(BASE+name+'?ref='+COMMIT,headers={
        'Authorization':'Bearer '+token,'Accept':'application/vnd.github.raw+json',
        'X-GitHub-Api-Version':'2022-11-28'})
    with build_opener(NoRedirect()).open(request,timeout=30) as res:
        data=res.read(200001)
    if len(data)>200000 or hashlib.sha256(data).hexdigest()!=FILES[name]:
        raise ValueError('private code pin')
    return data

def run():
    token=os.environ.get('ENGI_RESEARCH_TOKEN','').strip()
    dest=Path(os.environ['RUNNER_TEMP'])/'pattern-private'
    ready=False
    try:
        if token:
            dest.mkdir(mode=0o700)
            for name in FILES:
                data=fetch(name,token)
                fd=os.open(dest/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                with os.fdopen(fd,'wb') as f:f.write(data)
            ready=True
            print('PATTERN_PRIVATE_READY',flush=True)
        else:
            print('PATTERN_CONNECTION_REQUIRED',flush=True)
    except Exception:
        print('PATTERN_CONNECTION_UNAVAILABLE',flush=True)
    finally:
        if not ready:shutil.rmtree(dest,ignore_errors=True)
        with open(os.environ['GITHUB_OUTPUT'],'a',encoding='utf8') as out:
            out.write('ready='+str(ready).lower()+'\n')

    if not ready:raise SystemExit(1)

if __name__=='__main__':
    run()
