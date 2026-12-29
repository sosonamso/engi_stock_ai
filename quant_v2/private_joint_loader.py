"""Read a pinned private adapter into the runner's ephemeral directory only."""
import hashlib
import os
from pathlib import Path
import shutil
from urllib.request import Request, build_opener, HTTPRedirectHandler

COMMIT='03eba8f8189f98d077ed392b9c36982452818c24'
FILES={
    'joint_candidates.py':'bbf5e88720a952c864ff70edb9e54287162ad007a7d40ef19eab9e2e14198f99',
    'joint_feed.py':'dd56b741b370f2871dbf1f34968c93927c754320ef1340281d6f8e07c05227e1',
    'test_joint_candidates.py':'787bcf656b979a1901fe7d27a688c2ac1263978a5bf487f1905b51406a4fcb52',
    'joint_audit.py':'c50fab11af087404e2162c7d38d8b76fcc024e614a7af9577a7862e6bb95be76',
    'audit_cases.py':'127b80074d8f4e226519e31c95b21126b8f0eb366d39cca336852a8dbf77b527',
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
