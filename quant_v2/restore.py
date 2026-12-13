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
        for market in collect.MARKETS:
            row = db.execute("""
                SELECT min(date),max(date),count(distinct date),count(*),
                       sum(flag='CHECK'),sum(flag='NO_VOLUME')
                  FROM prices WHERE market=?
            """,(market,)).fetchone()
            print('AUDIT',market,*row,flush=True)
            if row[:2] != (start,end) and start==archive.START and end==archive.END:
                raise ValueError('boundary')
        for row in db.execute("""SELECT substr(date,1,4),count(distinct date),
                             sum(market='KOSPI'),sum(market='KOSDAQ'),
                             sum(flag='CHECK'),sum(flag='NO_VOLUME')
                             FROM prices GROUP BY 1 ORDER BY 1"""):
            print('ANNUAL',*row,flush=True)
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
