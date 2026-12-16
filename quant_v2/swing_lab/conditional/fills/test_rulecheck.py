import io,json,unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import numpy as np
from ..ledger import original
from .test_learn_outcomes import test_panel
from .bridge_labels import archive
from .priority import ORDER,TERMS,WEIGHT,compare,targets,prepare_log,fit,setup
from . import rulecheck as subject


class PriorityTest(unittest.TestCase):
    def test_order(self):
        a=np.arange(16)
        b=-a
        d=compare(a,b,np.ones(len(a)),20)
        self.assertEqual(list(d['B']),list(range(35,25,-1)))
        self.assertEqual(list(d['NU']),list(range(20,30)))
        self.assertEqual(d['pair'],d['NU'])
        self.assertEqual(d['priority'],d['B'][::-1])
        self.assertEqual(d['list'],d['NU'][::-1])
        v=compare(a*0,a*0,np.arange(len(a)),20)
        self.assertTrue(all(x==d['B']for x in v.values()))
        with self.assertRaises(ValueError):compare(a[:8],b[:8],a[:8])
        with self.assertRaises(ValueError):compare(a,np.full(len(a),np.nan),a)

    def test_effects(self):
        q=WEIGHT@np.array([5,12,8,13,12])
        self.assertEqual(list(q),[7,3,8,7,6,2])
        np.testing.assert_equal(WEIGHT.sum(axis=1),0.)
        self.assertEqual(subject.bracket(1999999999),'small')
        self.assertEqual(subject.bracket(2.e9),'mid')
        self.assertEqual(subject.bracket(2.e10),'large')

    def test_labels(self):
        d,top=test_panel()
        with redirect_stdout(io.StringIO()):
            h=archive(d,3000)
            alt=targets(d,first=2014,batch=2900)
            seq=fit(d,prepare_log(d),2014,2016,top)
        np.testing.assert_allclose(h['NU'],alt['NURaw'],equal_nan=True)
        self.assertEqual(seq['B'],top)

    def test_no_future_information(self):
        d,top=test_panel()
        with redirect_stdout(io.StringIO()):
            h=prepare_log(d)
            base=fit(d,h,2014,2016,top)
            for bag in h.values():
                for (s,m),u in bag.items():
                    if m>=2016:u[1]+=3.
            self.assertEqual(base,fit(d,h,2014,2016,top))

    def test_pipeline(self):
        db,top=test_panel(n=235)
        addon=original(db,[[]for _ in top],tag='rsi')
        p={'all':(60,db.days-1),'history':(60,db.days-1)}
        with redirect_stdout(io.StringIO())as fp,patch.object(subject,'REPS',40):
            seq=fit(db,prepare_log(db),2014,2016,top)
            sources=setup(db,seq)
            for t,v in enumerate(top):
                for k in ORDER:
                    for x in sources[k].values():
                        self.assertEqual([x.ids[j]for j in x.queue[t]],seq[k][t])
            for v,k in [('priority','B'),('list','NU')]:
                for e in ('B','touch'):
                    self.assertIs(sources[k][e].cap,sources[v][e].cap)
            subject.equal(db,seq,sources,p)
            subject.accounts(db,sources,p,addon,sizes=(30,100))
            for m in (0,5):subject.starts(db,sources,p['all'],m,'monthly',80)
        events=[s.split(' ',2)for s in fp.getvalue().splitlines()]
        def rows(k):return [json.loads(v)for _,t,v in events if t=='rsRule'+k]
        self.assertEqual(len(rows('Offer')),12)
        self.assertEqual(len(rows('Mean')),8)
        self.assertEqual(len(rows('Cash')),4*(5+6+5))
        self.assertEqual(len(rows('CI')),4*len(TERMS)*2)
        self.assertEqual(len(rows('Move')),4*4*2)
        self.assertEqual(len(rows('Window')),2)
        for q in rows('CI'):
            field='dd'if q['metric']=='draw'else 'cagr'
            values=[v[field]for v in rows('Cash')if all(v[k]==q[k]for k in ('period','entry','minute','size','overlay'))]
            self.assertAlmostEqual(q['diff'],(WEIGHT@values)[TERMS.index(q['term'])],places=5)
        for q in rows('Move'):
            if q['bucket']!='all':continue
            v={v['mode']:v['total']for v in rows('Cash')if all(v[k]==q[k]for k in ('period','entry','minute','size','overlay'))}
            self.assertAlmostEqual(q['total'],v['NU']-v['B'],places=5)
