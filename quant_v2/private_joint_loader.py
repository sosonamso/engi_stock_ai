"""Read a pinned private adapter into the runner's ephemeral directory only."""
import hashlib
import os
from pathlib import Path
import shutil
from urllib.request import Request, build_opener, HTTPRedirectHandler

COMMIT='b895b201fd1da953bd5e986f09d0b2d80aef570d'
FILES={
    'audit_cases.py':'127b80074d8f4e226519e31c95b21126b8f0eb366d39cca336852a8dbf77b527',
    'joint_audit.py':'9ff8019db7aebd299bc498d7a67760c38fa6b1116bd2aab024e19d5b2400e322',
    'joint_benchmark.py':'d37d2fedec646fb0eef86a00c5f2fc8b61af94a45daa4fa870716b469023de1b',
    'joint_candidates.py':'b46b8f55a74d5551bbea9ca5614c5c06b244abd43f92cbae912c36dddc78c59a',
    'joint_feed.py':'0f918d04e0250f174513a83c6b40f1b69c5ab58a3d3a4a0fd275f771390a6cb9',
    'test_joint_candidates.py':'ad11d4c3d6097c158f2217205c9a252a256fafe8f9d875a0bc91c290f3084d24',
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
