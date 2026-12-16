"""Cash reservations after a recovered touch. The sale date is not changed."""
from dataclasses import replace
import numpy as np

from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from .execution import plan,recovery_arms
from .learn_compare import ERAS,STAT,RANGES
from .hold_trials import tables
from .stop_touch import templates,Replay
from .reserve import MODES,Control,dissect
from .contest import bands

REPS=4000
MAIN=('all','main','recent')
SCENARIOS=dict(normal=(0,False),limited=(5,False),withR=(0,True),both=(5,True),adverse=(0,False))
PAIRS=[('low','close')]+[(k,v)for k in MODES[2:] for v in ('low','close')]


def test(db,src,entry,addon,spans,stress):
    arms=templates(src,entry)
    replay=Replay(db,arms)
    for distance in ('atr','fixed'):
        close=distance+'Close'
        low=distance+'Low'
        for p,span in spans.items():
            for case,(m,plus)in SCENARIOS.items():
                if stress!=(case=='adverse'):continue
                if p not in MAIN and case not in ('normal','limited'):continue
                meta=dict(entry=entry,case=case,period=p,distance=distance)
                result={}
                for mode in MODES:
                    controller=Control(db,arms,close,low,mode)
                    r=controller.run(span,m,[addon]if plus else [])
                    values=r.metrics()
                    if values['n']<10:raise ValueError('small sample')
                    if mode=='pause':
                        for v in r.trades:
                            if db.allowed[db.t[v.ix]]:assert v.day-1 not in controller.alerts
                    emit('rsRefillCash',**meta,mode=mode,r2=sum(not db.allowed[db.t[v.ix]] for v in r.trades),
                        earlier=r.earlier,idle=r.idle,seatDays=r.held,blocked=r.paused,
                        **{k:values[k]for k in STAT})
                    result[mode]=r
                for row in dissect(db,replay,result['close'],result['low'],close,low):
                    emit('rsRefillMove',**meta,**row)
                if p not in MAIN or stress:continue
                x=np.column_stack([np.diff(np.log(r.nav[1:]))for r in result.values()])
                for metric,v in bands(x,list(MODES),PAIRS,result['close'].length,60,REPS):
                    emit('rsRefillCI',**meta,metric=metric,block=60,**v)


def study(db):
    top=prepare(db)
    addon=replace(recovery_arms(db)['regular'],daily=2)
    spans={k:period(db,ERAS[k])for k in RANGES}
    for group in ('regular','hard'):
        for e,src in tables(plan(db,top,group)).items():
            test(db,src,e,addon,spans,group=='hard')
