"""Restore the complete, verified panel to a new private SQLite database."""
import csv
import io
import os
from pathlib import Path
import sqlite3
import sys
from collections import Counter

import archive
import clean
import collect
import panel
from vault import Draft

TEXT = set('date market ticker name quality security event segment'.split())
REAL = set('factor adj_open adj_high adj_low adj_close adj_volume mean_amount20'.split())


def rows(data, header):
    reader = csv.reader(io.StringIO(data.decode('utf-8'),newline=''))
    if next(reader) != header:
        raise ValueError('data format')
    for row in reader:
        if len(row) != len(header):
            raise ValueError('column count')
        yield tuple(x if x != '' else None for x in row)


def restore(store, key, destination, *, groups=None, validate=True):
    groups = groups or panel.baseline()
    names, fingerprint, history, tail = panel.chain(store, groups)
    if len(history)!=len(groups):
        raise ValueError('incomplete historical panel')
    out = Path(destination)
    out.parent.mkdir(parents=True,exist_ok=True)
    working = out.with_suffix('.partial.sqlite')
    if out.exists() or working.exists() or out==working:
        raise FileExistsError('choose a fresh destination')
    columns = [c+' '+('TEXT' if c in TEXT else 'REAL' if c in REAL else 'INTEGER')
               for c in clean.COLUMNS]
    db = sqlite3.connect(working)
    try:
        db.execute('CREATE TABLE panel ('+', '.join(columns)+',PRIMARY KEY(date,market,ticker)) WITHOUT ROWID')
        db.execute('CREATE TABLE departures (noticed_on TEXT,market TEXT,ticker TEXT,last_seen TEXT,reason TEXT,PRIMARY KEY(noticed_on,market,ticker)) WITHOUT ROWID')
        db.execute('CREATE VIEW candidates AS SELECT * FROM panel WHERE eligible=1')
        db.execute("CREATE VIEW review AS SELECT * FROM panel WHERE quality!='OK' OR event IN ('BASIS_CHANGE','NO_BASIS','LARGE_MOVE','TYPE_CHANGE')")
        db.execute('CREATE TABLE sessions (date TEXT PRIMARY KEY,kospi INTEGER,kosdaq INTEGER,eligible INTEGER)')
        insert = 'INSERT INTO panel VALUES ('+','.join('?' for _ in columns)+')'
        parent, totals = '', Counter()
        for label in history+tail:
            files, state = panel.load_bundle(store,key,label,fingerprint,parent)
            if label in history:
                expected = [d for d in groups[label[len(panel.HIST):]] if d not in collect.CLOSED]
            else:
                expected = [label[len(panel.DAILY):]]
            if state['sessions'] != expected:
                raise ValueError('session coverage')
            with db:
                for day in expected:
                    db.executemany(insert,rows(files[day+'.csv'],clean.COLUMNS))
                    db.executemany('INSERT INTO departures VALUES (?,?,?,?,?)',
                                   rows(files[day+'_issues.csv'],clean.ISSUES))
                    a,b,n,c,idle,ok = db.execute("""
                        SELECT sum(market='KOSPI'),sum(market='KOSDAQ'),count(*),
                               sum(quality='CHECK'),sum(quality='NO_VOLUME'),sum(eligible)
                        FROM panel WHERE date=?""",(day,)).fetchone()
                    if not a or not b or a+b!=n:
                        raise ValueError('two-market coverage')
                    totals.update(dict(days=1,KOSPI=a,KOSDAQ=b,rows=n,CHECK=c,NO_VOLUME=idle,eligible=ok))
                    db.execute('INSERT INTO sessions VALUES (?,?,?,?)',(day,a,b,ok))
                if any(state['counts'].get(k,0)!=v for k,v in totals.items()):
                    raise ValueError('aggregate mismatch')
                if label==history[-1] and validate:
                    panel.validate_baseline(state)
            parent = names[label]
            print('READ_BACK',label,flush=True)
        if db.execute('pragma integrity_check').fetchall()!=[('ok',)]:
            raise ValueError('database integrity')
        if db.execute('select count(*) from panel').fetchone()[0]!=totals['rows']:
            raise ValueError('final row count')
    finally:
        db.close()
    # Hard-link creation is atomic and refuses to replace an existing file.
    os.link(working, out)
    working.unlink()
    panel.summarize('CLEAN_RESTORE_OK', totals)
    return totals


if __name__=='__main__':
    try:
        dest = Path(sys.argv[1]) if len(sys.argv)>1 else collect.DATA/'panel.sqlite'
        restore(Draft(), os.environ['KRX_TOKEN'].strip(), dest)
    except Exception as e:
        print('EXPORT_FAILED',type(e).__name__)
        sys.exit(1)
