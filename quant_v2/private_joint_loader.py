"""Read a pinned private adapter into the runner's ephemeral directory only."""
import hashlib
import os
from pathlib import Path
import shutil
from urllib.request import Request, build_opener, HTTPRedirectHandler

COMMIT='3aae505fe64fc026bd92a7780655240e3edca6e4'
FILES={
    'joint_candidates.py':'5ee89a2e447cba3b68cf3145d790da14c46718dcd2981b509d5d7530573f681a',
    'joint_feed.py':'687be7729fe07b88bb3fa2b1c7a72d781247a849d6cf0b7a903dd01c54770168',
    'test_joint_candidates.py':'a93bb26587bc821eb193b17877833e4bae62b096c86321eea78f7789fd0b1cd8',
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
