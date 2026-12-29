"""Read a pinned private adapter into the runner's ephemeral directory only."""
import hashlib
import os
from pathlib import Path
import shutil
from urllib.request import Request, build_opener, HTTPRedirectHandler

COMMIT='d6b0d45d949c9f31b496b8207d0f3be0a6a868c3'
FILES={
    'joint_candidates.py':'bbf5e88720a952c864ff70edb9e54287162ad007a7d40ef19eab9e2e14198f99',
    'joint_feed.py':'d2cfa238c14450553d54495580b8c5688c6d7556814287619a7c2c7807fd6888',
    'test_joint_candidates.py':'07453f25939f2ff2fded1850c0635215f631829f5e06b35650b6dc6ae5dd521e',
}
BASE='https://api.github.com/repos/sosonamso/engi_stock_research/contents/daily_joint/'

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('unexpected redirect')

def fetch(name,token):
    request=Request(BASE+name+'?ref='+COMMIT,headers={
        'Authorization':'Bearer '+token,'Accept':'application/vnd.github.raw+json',
        'X-GitHub-Api-Version':'2022-11-28'})
    with build_opener(NoRedirect()).open(request,timeout=30) as res:
        data=res.read(100001)
    if len(data)>100000 or hashlib.sha256(data).hexdigest()!=FILES[name]:
        raise ValueError('private code pin')
    return data

def run():
    token=os.environ.get('ENGI_RESEARCH_TOKEN','').strip()
    dest=Path(os.environ['RUNNER_TEMP'])/'joint-private'
    ready=False
    try:
        if token:
            dest.mkdir(mode=0o700)
            for name in FILES:
                data=fetch(name,token)
                fd=os.open(dest/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                with os.fdopen(fd,'wb') as f:f.write(data)
            ready=True
            print('JOINT_PRIVATE_READY',flush=True)
        else:
            print('JOINT_CONNECTION_REQUIRED',flush=True)
    except Exception:
        print('JOINT_CONNECTION_UNAVAILABLE',flush=True)
    finally:
        if not ready:shutil.rmtree(dest,ignore_errors=True)
        with open(os.environ['GITHUB_OUTPUT'],'a',encoding='utf8') as out:
            out.write('ready='+str(ready).lower()+'\n')

if __name__=='__main__':
    run()
