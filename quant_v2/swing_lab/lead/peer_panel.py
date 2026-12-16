"""Manual-only reference join using the unchanged frozen price panel writer."""
import csv
from functools import partial
import io
import os
import traceback

from .. import data
from .reference import attach


def build():
    import investor_input
    os.umask(0o077)
    if os.environ.get('STUDY')=='leader_stop_nushadow':
        from ..conditional.fills.nushadow import read
        return read()
    root = data.folder()
    root.mkdir(mode=0o700)
    store = data.b.Draft()
    key = os.environ['KRX_TOKEN'].strip()
    if os.environ.get('STUDY') in ('leader_stop_holdreview','leader_stop_holdai','leader_stop_reentry','leader_stop_tailcheck','leader_stop_unscored'):
        from ..conditional.fills.hold_points import load_check
        load_check(store,key,root)
    if os.environ.get('STUDY')=='leader_stop_jumps':
        from ..conditional.fills.score_tape import restore as chart_check
        chart_check(store,key,root)
    if os.environ.get('STUDY')=='leader_stop_volumes':
        from ..conditional.fills.volumes import restore
        return restore(store,key,root)
    if os.environ.get('STUDY')=='leader_stop_clock':
        from ..conditional.fills.clock import restore
        return restore(store,key,root)
    flow = {day:{} for day in investor_input.DATES}
    raw = store.read(investor_input.LABEL,key)['rows.csv']
    for code,day,vol,foreign,inst,program in csv.reader(io.TextIOWrapper(io.BytesIO(raw),encoding='utf8')):
        if day in flow and int(vol)>0:
            assert code not in flow[day]
            flow[day][code] = (int(vol),int(foreign),int(inst),int(program))
    assert any(flow.values())
    del raw
    reader=partial(data.b.data.frame,bars=True)
    if os.environ.get('STUDY','').startswith('leader_stop_'):
        from ..conditional.observations import capture
        reader=capture(root)
        if os.environ.get('STUDY')=='leader_stop_interruption':
            from ..conditional.fills.break_data import attach as event_flags
            reader=event_flags(reader,root)
        if os.environ.get('STUDY')=='leader_stop_scorejoint':
            from ..conditional.fills.score_readiness import attach as amount_check
            reader=amount_check(reader,root)
    frames = data.b.rank_ic.stream(store,key,reader=reader)
    if os.environ.get("STUDY") == "leader_stop_relative":
        from ..conditional import benchmarks
        frames=benchmarks.attach(frames,root)
    if os.environ.get("STUDY") == "leader_robust":
        from .identity import coverage
        frames = coverage(frames,root)
    if os.environ.get("STUDY") in ("leader_earnings","leader_challenge","leader_stop_filings","leader_stop_drift"):
        from .releases import connect
        frames = connect(frames,root)
    data.save_panel(attach(frames,root),root,flow)


if __name__=='__main__':
    try:
        build()
    except Exception as exc:
        print('LAB_DATA_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
