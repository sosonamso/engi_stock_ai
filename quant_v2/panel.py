"""Sealed historical partitions, atomic daily increments and a resumable checkpoint."""
import hashlib
import json
import re
import sys
from pathlib import Path
import os
from collections import Counter, defaultdict

import archive
import clean
import collect
import master
import posting
from vault import Draft

HIST = 'panel1_'
DAILY = 'daily1_'
BASE = dict(days=4171, KOSPI=3843518, KOSDAQ=5571023, rows=9414541, CHECK=125, NO_VOLUME=291782)
ASSET = re.compile(r'^(\d{4}Q[1-4]|panel1_\d{4}Q[1-4]|daily1_\d{8})-(\d+)-[0-9a-f]{64}\.es1$')


def baseline():
    groups = defaultdict(list)
    for day in reversed(list(collect.dates(archive.START, archive.END))):
        groups[archive.quarter(day)].append(day)
    return dict(groups)


def catalog(store):
    files = {}
    for name in sorted(store.assets):
        match = ASSET.fullmatch(name)
        if match:
            files[match[1]] = name
    return files


def chain(store, groups):
    names = catalog(store)
    src = [names[q] for q in groups]
    fingerprint = hashlib.sha256('\n'.join(src).encode()).hexdigest()
    labels = [HIST+q for q in groups]
    existing = sorted(k for k in names if k.startswith(HIST))
    tail = sorted(k for k in names if k.startswith(DAILY))
    if existing != labels[:len(existing)] or (tail and existing != labels):
        raise ValueError('historical partition gap')
    if tail and tail != [DAILY+d for d in posting.sessions_after(archive.END,tail[-1][len(DAILY):])]:
        raise ValueError('daily partition gap')
    return names, fingerprint, existing, tail


def load_bundle(store, key, label, fingerprint, parent):
    files = store.read(label, key)
    state = json.loads(files['state.json'])
    if (state['schema'] != 1 or state['label'] != label or state['base'] != fingerprint
            or state['parent'] != parent or state['day'] != state['sessions'][-1]
            or (label.startswith(DAILY) and state['day'] != label[len(DAILY):])):
        raise ValueError('checkpoint mismatch')
    return files, state


def seal_bundle(store, key, label, state, data, days, fingerprint, parent):
    if label in catalog(store):
        raise ValueError('existing partition')
    if len(store.assets) >= 990:
        raise RuntimeError('archive capacity')
    if len(store.assets) >= 900:
        print('::warning::Plan an additional private archive before capacity is reached.')
    state.update(label=label, base=fingerprint, parent=parent, sessions=days)
    data['state.json'] = json.dumps(state,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    # Draft.write downloads, authenticates, unpacks and byte-compares the entire bundle.
    store.write(label,key,data)
    return catalog(store)[label]


def batches_from(source, day):
    result = {}
    for m in collect.MARKETS:
        rows = collect.decode(source[f'{day}_{m}.json'])
        if rows and len(rows) < 300:
            raise ValueError('short response')
        result[m] = rows
    return result


def summarize(label, values):
    print(label, json.dumps(dict(values), sort_keys=True, separators=(',',':')), flush=True)


def validate_baseline(state):
    if state['day'] != archive.END or any(state['counts'].get(k,0) != v for k,v in BASE.items()):
        raise ValueError('baseline totals')
    if not state['counts'].get('eligible',0):
        raise ValueError('no qualifying history')


def put_session(data, day, state, batches, mapping):
    panel, events, counts = clean.advance(state, day, batches, master.match(mapping, batches))
    data[day+'.csv'] = panel
    data[day+'_issues.csv'] = events
    return counts


def build_history(store, key, groups, start_index, state, fingerprint, parent, meta, validate=True):
    for label, expected in list(groups.items())[start_index:]:
        print('CLEANING',label,flush=True)
        raw = store.read(label,key)
        if not raw:
            raise ValueError('missing original')
        days, data, stats, mapping = [], {}, Counter(), {}
        for day in expected:
            batches = batches_from(raw,day)
            if not any(batches.values()) and day in collect.CLOSED:
                continue
            if not all(batches.values()) or day in collect.CLOSED:
                raise ValueError('market coverage')
            if not days:
                mapping = meta.snapshot(day,batches)
                data['classes.json'] = json.dumps(mapping,ensure_ascii=False).encode()
            stats.update(put_session(data,day,state,batches,mapping))
            days.append(day)
        if not days:
            raise ValueError('empty quarter')
        if validate and label == list(groups)[-1]:
            validate_baseline(state)
        state['disabled'] = sorted(meta.disabled)
        parent = seal_bundle(store,key,HIST+label,state,data,days,fingerprint,parent)
        summarize('SEALED '+label,stats)
    return parent


def pair_status(batches,state):
    for m,rows in batches.items():
        if not rows:
            return 'EMPTY'
        n = state['recent'][m]
        if len(rows) < max(300, n*0.9):
            return 'SHORT'
        overlap = sum(m+'/'+r['ISU_CD'].strip() in state['active'] for r in rows)
        if overlap < n*0.9:
            return 'LOW_OVERLAP'
    return 'OK'


def daily(store, key, state, parent, fingerprint, feed, meta, now):
    through = posting.target(now)
    missing = posting.sessions_after(state['day'], through)
    for day in missing:
        if feed.n > archive.LIMIT-6:
            print('::warning::Backlog retained for the next run.')
            return 'BACKLOG'
        # Never archive a single market or an empty response as a finished day.
        src='KRX'
        if os.environ.get('NH_STAGE'):
            import nh_sources
            data,batches,src=nh_sources.choose(Path(os.environ['NH_STAGE']),day,state,feed,now,pair_status)
        else:
            data = {f'{day}_{m}.json':feed.get(day,m) for m in collect.MARKETS}
            batches = {m:collect.decode(data[f'{day}_{m}.json']) for m in collect.MARKETS}
        status = pair_status(batches,state)
        if status != 'OK':
            if posting.overdue(day,now):
                print('::error::Missing expected session',day,status,flush=True)
                return 'OVERDUE'
            print('AWAITING_SOURCE',day,status,flush=True)
            return 'WAITING'
        mapping = {} if src=='NH_PLUG' else meta.snapshot(day,batches)
        data['classes.json'] = json.dumps(mapping,ensure_ascii=False).encode()
        stats = put_session(data,day,state,batches,mapping)
        if stats['CHECK']+stats['NO_VOLUME'] > stats['rows']*0.5:
            raise ValueError('abnormal flag count')
        state['disabled'] = sorted(meta.disabled)
        parent = seal_bundle(store,key,DAILY+day,state,data,[day],fingerprint,parent)
        summarize('SEALED '+day,stats)
        if src=='NH_PLUG' and day!=missing[-1]:
            print('::warning::Backlog retained for the next run.')
            return 'BACKLOG'
    return 'UPDATED' if missing else 'CURRENT'


def recheck_access(store,key,state,meta,requested):
    """A manual check also works between postings, without rewriting past panels."""
    day=state['day']
    for m in collect.MARKETS:
        marker='masterok1_'+day+'_'+m
        if not requested:
            if m in meta.disabled and any(a.startswith(marker+'-') for a in store.assets):
                if store.read(marker,key).get('approved')==marker.encode():
                    meta.disabled.discard(m)
            continue
        meta.disabled.discard(m)
        result=meta.get(day,m)
        matched=[info for code,info in result.items() if m+'/'+code in state['active']]
        common=sum(kind=='보통주' and group=='주권' for _,kind,group in matched)
        if common and len(matched)>=0.9*state['recent'][m]:
            print('MASTER_VERIFIED',m,day,'matched',len(matched),'common',common,flush=True)
            if m in state.get('disabled',[]) and not any(a.startswith(marker+'-') for a in store.assets):
                store.write(marker,key,{'approved':marker.encode()})
        else:
            print('MASTER_UNVERIFIED',m,day,'matched',len(matched),'common',common,flush=True)
            if m in state.get('disabled',[]):
                meta.disabled.add(m)


def run(store,key,feed,meta,now,*,groups=None,validate=True,recheck=False):
    groups = groups or baseline()
    names, fingerprint, existing, tail = chain(store,groups)
    labels = existing+tail
    parent = ''
    if labels:
        parent = names[labels[-1]]
        _, state = load_bundle(store,key,labels[-1],fingerprint,names[labels[-2]] if len(labels)>1 else '')
        if not recheck:
            meta.disabled.update(state.get('disabled',[]))
    else:
        state = clean.make_state()
    if len(existing) != len(groups):
        parent = build_history(store,key,groups,len(existing),state,fingerprint,parent,meta,validate)
    if not tail and validate:
        validate_baseline(state)
    if not tail:
        summarize('BASELINE_OK',state['counts'])
    recheck_access(store,key,state,meta,recheck)
    status = daily(store,key,state,parent,fingerprint,feed,meta,now)
    print('PANEL',status,state['day'],'requests',feed.n,'metadata',meta.calls,flush=True)
    summarize('TOTAL',state['counts'])
    summarize('LAST',state['recent'])
    if meta.disabled:
        print('::warning::No issue master access for',' '.join(sorted(meta.disabled)),
              '- provisional classifications retained.')
    return status


def main():
    secret = os.environ['KRX_TOKEN'].strip()
    if not secret:
        raise ValueError('missing token')
    recheck = '--recheck-master' in sys.argv
    metadata = master.Metadata(secret)
    # Both services returned 401 at initial preflight. Do not probe again until requested.
    store = Draft()
    if not recheck and not any(k.startswith(HIST) for k in catalog(store)):
        metadata.disabled.update(collect.MARKETS)
    status = run(store,secret,archive.Feed(secret),metadata,collect.today(),recheck=recheck)
    return int(status in ('OVERDUE','BACKLOG'))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        # Avoid printing raw responses, credentials, symbol data or exception text.
        print('PANEL_FAILED',type(e).__name__,flush=True)
        sys.exit(1)
