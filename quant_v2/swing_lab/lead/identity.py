"""Coverage checks only. Never join via a later table. Never log an issuer."""
import unicodedata
import numpy as np
from .reference import previous


def normalize(s):
    raw = ''.join(unicodedata.normalize('NFKC',s).upper().split())
    for token in ('주식회사','(주)','보통주'):
        raw = raw.removeprefix(token).removesuffix(token)
    return raw


def audit_rows(frame,names,book,groups):
    day,px,keys,x,_ = frame
    ok = np.isfinite(x).all(1)
    if ok.sum()<2:
        return np.empty((0,5),'i4')
    result = []
    for i in np.flatnonzero(ok):
        key = keys[i]
        c = key[1].decode('ascii')
        label = names[key]
        entry = book.get(c)
        group = -1
        code = int(bool(entry))
        match = normal = 0
        if entry:
            match = int(entry[0].replace(' ','')==label.replace(' ',''))
            norm = normalize(label)
            if match or (norm and norm==normalize(entry[0])):
                group=groups.setdefault(entry[1],len(groups))
                normal=1
        result.append((code,match,normal,group,int(label.strip() in (c,'A'+c,''))))
    return np.array(result,'i4')


def coverage(frames,root):
    import json
    from pathlib import Path
    books = json.loads(Path('industries.json').read_text())
    groups={}
    with (root/'coverage').open('wb') as f:
        for frame,names in frames:
            day=frame[0]
            if day<='20261214':
                audit_rows(frame,names,previous(day,books),groups).tofile(f)
            yield frame,names
