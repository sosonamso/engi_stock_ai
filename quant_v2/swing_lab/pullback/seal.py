"""Explicit owner-only handoff of one immutable checkpoint. No raw market inputs."""
import os
import traceback

from .. import rebuild
from ..data import folder
from .checkpoint import persist, FILENAME


def seal():
    from vault import Draft, REPO
    if not (rebuild.requested('pullback_checkpoint') and
            os.environ.get('GITHUB_REPOSITORY')==REPO and
            os.environ.get('GITHUB_REF')=='refs/heads/main' and
            os.environ.get('GITHUB_ACTOR')==os.environ.get('GITHUB_TRIGGERING_ACTOR')==
            REPO.split('/')[0]):
        raise PermissionError('manual owner request required')
    blob = (folder()/FILENAME).read_bytes()
    status = persist(Draft(),os.environ['KRX_TOKEN'].strip(),blob)
    print('PULL_CHECKPOINT',status,flush=True)


if __name__=='__main__':
    try:
        seal()
    except Exception as exc:
        print('PULL_CHECKPOINT_ERROR',type(exc).__name__,
              [f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
