"""Day orders committed at the decision close. Stress the unknown intraday path."""
from dataclasses import replace
import numpy as np
from ..data import O,C,H
from ..evaluate import emit
from .events import find,features
from .walk import annual,labels
from .metrics import blocks,describe
from .outcomes import play,PRIMARY
from .report import report,masks

LIMIT = replace(PRIMARY,order='limit',cap=.28)
TRIGGER = replace(PRIMARY,order='trigger',cap=.05)


def study(db):
    # Independent in-memory reproduction of the original opening comparator.
    # Never persist any weights or scores in this read-only diagnostic.
    from .checkpoint import create
    create(db)
    base = find(db)
    for tag,rule in [('trigger',TRIGGER),('limit',LIMIT)]:
        e = base
        then = db.tape[db.lut[e.t,e.sid]]
        if tag=='trigger':
            e = e.subset(then[:,H]*1.001<=then[:,C]*(1.+rule.cap))
        out,y = labels(db,e,rule)
        fit = annual(db,e,*features(db,e),y,out,rule,tag=tag)
        report(db,fit,tag,short=True)
        choices = masks(db,fit)
        v = db.tape[db.lut[e.t,e.sid]]
        op = db.tape[db.lut[np.minimum(e.t+1,db.days-1),e.sid],O]
        late = (op<v[:,H]*1.001) if tag=='trigger' else (op>v[:,C]*.98)
        for name,other in [('adverse',rule),('optimistic',replace(rule,favorable_entry=True)),
                           ('stop3',replace(rule,stop=.03)),('hard',replace(rule,slip=.002,
                                                                         through=.002,extra_stop=.002,cut=1.))]:
            target = play(db,e,other)
            for label,span in [('dev',(2019,2023)),('test',(2024,2026))]:
                a,b = db.span(*span)
                window = (e.t>=a)&(e.t<=b)
                for flag in ('all','q90','p55'):
                    use = window&choices[flag]
                    emit('pbOrder',group=tag,mode=flag,case=name,period=label,
                         late=(use&target.fill&late).sum(),**describe(target,use),
                         **blocks(e,target,use,(a,b),20))
