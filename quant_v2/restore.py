"""Restore the owner's quarterly snapshots into a fresh local research database."""
import collections
import os
from pathlib import Path
import sys
import archive
import collect
from vault import Draft


def restore(store, key, dest, start=archive.START, end=archive.END):
    out = Path(dest)
    if (out/'krx.sqlite').exists():
        raise FileExistsError('choose an empty destination')
    db = collect.init(out)
    days = collections.defaultdict(list)
    for d in collect.dates(start, end):
        days[archive.quarter(d)].append(d)
    try:
        stamp = collect.today().strftime('%Y%m%d')
        for label, group in days.items():
            records = store.read(label, key)
            for d in group:
                counts = []
                for market in collect.MARKETS:
                    body = records[f'{d}_{market}.json']
                    rows = collect.decode(body)
                    counts.append(len(rows))
                    collect.save(db,d,market,rows,stamp)
                if (not all(counts) and (any(counts) or d not in collect.CLOSED)):
                    raise ValueError('session mismatch')
            print('RESTORED',label,flush=True)
        if db.execute('pragma integrity_check').fetchone() != ('ok',):
            raise ValueError('SQLite consistency')
        if db.execute('select sum(n) from progress').fetchone() != db.execute('select count(*) from prices').fetchone():
            raise ValueError('row count')
        collect.report(db,out,start,end,'복구 검증 완료 · 한국거래소 통계정보')
        print('RESTORE_OK',db.execute('select count(*) from prices').fetchone()[0])
    finally:
        db.close()


if __name__ == '__main__':
    try:
        restore(Draft(),os.environ['KRX_TOKEN'].strip(), collect.DATA/'restored')
    except Exception as exc:
        print('RESTORE_FAILED', type(exc).__name__)
        sys.exit(1)
