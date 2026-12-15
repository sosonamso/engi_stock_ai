"""Public report checks. No input archive or credentials required."""
import json
from pathlib import Path
import unittest

import numpy as np
import four_history
import four_uncertainty


ROOT=Path(__file__).resolve().parent.parent


def js_constant(name,variable):
    content=(ROOT/name).read_text()
    return json.loads(content.split('window.'+variable+' = ',1)[1].split(';',1)[0])


class TestFourHistory(unittest.TestCase):
    def test_public_statistics(self):
        study=js_constant('compare-history.js','EngiHistory')
        self.assertEqual(len(study),17)
        for label,rows in study.items():
            self.assertEqual(set(rows),set(four_history.TRIALS))
            for data in rows.values():
                self.assertLessEqual(set(data),set(four_history.METRICS)|{'month','wr20','ev20'})
                p=data['win']/100
                net=p*(data['gain'] or 0)-(1-p)*(data['loss'] or 0)
                self.assertAlmostEqual(net,data['avg'],delta=2e-5)
                if label in ('main','full'):
                    self.assertEqual(len(data['month']),60 if label=='main' else 96)
                    self.assertAlmostEqual((data['month'][-1]-1)*100,data['total'],delta=2.e-5)
        self.assertEqual(study['main']['base']['n'],552)
        self.assertEqual(study['main']['lstm']['entryDays'],51)
        self.assertEqual(study['2020']['mlp']['loss'],None)

    def test_joint_comparison(self):
        table=js_constant('compare-history.js','EngiHistory')['main']
        _,r=four_uncertainty.monthly(table)
        self.assertEqual((sum(r[:,0]>0),sum(r[:,0]<0),sum(r[:,0]==0)),(39,20,1))
        self.assertAlmostEqual(100*np.expm1(r[r[:,0]>0,0]).mean(),4.24,delta=.005)
        for key,estimate in four_uncertainty.paired(table,reps=200).items():
            self.assertLess(estimate['low'],estimate['high'])
            self.assertAlmostEqual(estimate['delta'],table[key]['cagr']-table['base']['cagr'],delta=.0001)
        with self.assertRaises(ValueError):four_uncertainty.paired(table,7)

    def test_window_counts(self):
        samples=js_constant('compare-ranges.js','EngiRanges')
        evidence=js_constant('compare-ranges.js','EngiEvidence')
        for period,total in [('main',59),('full',95)]:
            self.assertEqual(evidence[period]['months'],total+1)
            for h in ['1','3','6','12','24']:
                for k,s in samples[period][h].items():
                    self.assertEqual(s['count'],total+1-int(h))
                    self.assertLessEqual(s['both'],s['smallerDD'])
                    self.assertLessEqual(s['both'],s['above'])
                    self.assertLessEqual(s['positive']+s['idle'],s['count'])
                    if k=='base':
                        self.assertEqual(s['tied'],s['count'])
                        self.assertEqual(s['both'],0)
