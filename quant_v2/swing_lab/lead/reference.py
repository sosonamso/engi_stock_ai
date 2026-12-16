"""Read pinned public reference files before restoring any private data."""
import json
from pathlib import Path


def public():
    import extra_public
    dates = json.loads(Path('extra_dates.json').read_text())['dart']
    books = {}
    for stamp,sha in dates.items():
        pub = extra_public.kst(stamp)
        try:
            raw = extra_public.get('mudlbum/stockpulse',sha,'data-store/fundamentals/kr.json',24_000_000)
            rows = extra_public.earnings(json.loads(raw),pub[:8])
            if rows:
                books[pub] = rows
        except (OSError,ValueError,KeyError,TypeError) as e:
            print('FILING_GAP',pub,type(e).__name__,flush=True)
    Path('lead_public.json').write_text(json.dumps(books,allow_nan=False))


def previous(day, tables, strict=False):
    key = max((d for d in tables if (d[:8]<day if strict else d[:8]<=day)),default=None)
    return tables[key] if key else {}


def join_row(k,name,book,earnings,groups):
    code = k[1].decode('ascii')
    r = book.get(code)
    gid = -1
    if r and name.replace(' ','')==r[0].replace(' ',''):
        gid = groups.setdefault(r[1],len(groups))
    # Public earnings carry only ticker IDs. Require an independent name check.
    if gid>=0 and code in earnings:
        return gid,*earnings[code][:2]
    return gid,float('nan'),float('nan')


def attach(frames,root):
    """Stream the same frames. No identifiers, raw statements or codes saved."""
    import numpy as np
    sector = json.loads(Path('industries.json').read_text())
    statements = json.loads(Path('lead_public.json').read_text())
    print('LABROW ldSources',json.dumps(dict(industry=sorted(sector),earnings=sorted(statements))))
    groups = {}
    with (root/'peers').open('wb') as f:
        for frame,names in frames:
            day,prices,keys,x,_ = frame
            if day <= '20261214':
                ok = np.isfinite(x).all(1)
                if ok.sum()>=2:
                    book = previous(day,sector)
                    info = previous(day,statements,True)
                    items = [join_row(keys[i],names[keys[i]],book,info,groups)
                             for i in np.flatnonzero(ok)]
                    np.asarray(items,'f8').tofile(f)
            yield frame,names


if __name__=='__main__':
    public()
