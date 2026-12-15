import copy
import datetime as dt
import json
import os
import unittest
from unittest.mock import patch
import numpy as np
import collect

from ..frozen_review import horizon
from .paper import validate,persist,verify_files,assemble,receipt
from .paper_review import reconstruct
from .test_frozen import mock_panel
from .frozen import portfolios


class Stub:
    def __init__(self,now):
        self.assets={}
        self.docs={}
        self.when=now
    def read(self,k,key):
        return self.docs.get(k,{})
    def write(self,k,key,data):
        assert k.startswith('swingtrial1_') and k not in self.docs
        self.docs[k]=data
        self.assets[k+'-stamp']=1
    def request(self,path):
        return dict(name=next(iter(self.assets)),state='uploaded',updated_at=self.when.isoformat())


def make(state='weak'):
    db,scores=mock_panel()
    days=horizon('20261215')
    db.dates[-1]=days[0]
    db.breadth[-2]=(.25,.25)
    db.breadth[-1]=dict(weak=(.375,.25),strong=(.75,.75),wait=(.25,.5))[state]
    db.allowed=db.breadth[:,0]>=.5
    keys=[f'{j:06d}' for j in range(88)]
    markets=[(0,v.encode('ascii')) for v in keys]
    for ix in (-2,-1):
        sl=db.sl(db.days+ix)
        for j,f in enumerate(db.breadth[ix]):
            db.x[sl,20+j]=np.where(np.arange(88)<88*f,1.,-1.)
    db.x[:,32]=.035
    st,ls,books=portfolios(db,scores,full=False)
    top=[keys[j-db.ptr[-2]] for j in ls['B'][-1]]
    anchor=dict(top=top,allow=bool(db.allowed[-1]),date=days[0],entry=days[1])
    with patch.dict(os.environ,GITHUB_SHA='a'*40,GITHUB_RUN_ID='31'):
        doc=assemble(db,anchor,keys,st,ls,books)
    prev=('20261214',{},markets,db.x[db.sl(db.days-2)],None)
    rows={k:tuple(db.tape[db.lut[-1,j],:6]) for j,k in enumerate(markets)}
    today=(days[0],rows,markets,db.x[db.sl(db.days-1)],None)
    later={k:(1,r[2],r[2],r[2],r[2],r[2]) for k,r in rows.items()}
    frames=[today]+[(d,later,None,None,None) for d in days[1:]]
    return doc,prev,frames


class TestResearchPaper(unittest.TestCase):
    def test_precommit_and_settlement(self):
        verify_files()
        for k in ['weak','strong','wait']:
            record,prev,frames=make(k)
            validate(record)
            self.assertEqual(record['state'],k)
            for m in [1,3,20]:
                self.assertIsNone(reconstruct(record,prev,frames[:m]))
            results=reconstruct(record,prev,frames)
            for version in ['std','strict']:
                self.assertEqual(results['B'][version]['n'],10 if k=='strong' else 0)
                self.assertEqual(results['HP'][version]['n'],0 if k=='wait' else 10)
                self.assertEqual(results['HP'][version]['time'],10 if k=='strong' else 0)
                if k=='wait':self.assertEqual(results['HP'][version]['total'],0)
            with self.assertRaises(ValueError):
                reconstruct(record,prev,frames[:5]+frames[6:])

    def test_modified_terms_and_features(self):
        doc,prev,frames=make()
        item=next(iter(doc['terms']))
        bad=copy.deepcopy(doc)
        bad['terms'][item]['qty']+=1
        with self.assertRaises(ValueError):validate(bad)
        frames[0][3][0,0]+=1
        with self.assertRaises(ValueError):reconstruct(doc,prev,frames)

    def test_preopen_replay_and_timing(self):
        now=dt.datetime(2026,12,16,7,30,tzinfo=collect.KST)
        store=Stub(now)
        doc,_,_=make()
        with patch('swing_lab.rebuild.paper.origin',return_value=doc['origin']):
            self.assertEqual(persist(store,'',doc,now)[0],'SEALED')
            self.assertEqual(persist(store,'',doc,now)[0],'PRESERVED')
            change=copy.deepcopy(doc)
            change['signals']['HP'].reverse()
            with self.assertRaises(ValueError):persist(store,'',change,now)
            store.when=now.replace(hour=9,minute=0)
            with self.assertRaises(ValueError):persist(store,'',doc,now)
            store.assets['swingtrial1_20261215-again']=3
            with self.assertRaises(ValueError):persist(store,'',doc,now)
        self.assertEqual(len(store.docs),1)
