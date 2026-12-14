"""Synthetic paths for the encrypted performance ledger, including non-trading days."""
import datetime as dt
import unittest
from unittest.mock import patch
from cryptography.hazmat.primitives.asymmetric import rsa

import b_tracking as tr
import b_web as b
import b_publish as pub


def sessions():
    return b.posting.sessions_after('20260801','20261211')[-61:]


def basket(date, entry, codes=range(10), allow=True):
    stocks = [dict(code=str(990000+i), market='KOSPI' if i<4 else 'KOSDAQ', name='TEST '+str(i),
                   close=10000+i*50, stop=.08, week=-.025, month=.11, change=.012) for i in codes]
    return dict(date=date,entry=entry,stocks=stocks,total=523,above=346 if allow else 240,allow=allow)


def sample_history(timely=False):
    days = []
    dates = sessions()
    for n, date in enumerate(dates):
        order = [2,0,1,3,4,5,6,7,8,10] if n == len(dates)-1 else range(10)
        row = basket(date,b.next_open(date),order,n!=2)
        prices = {(int(i>=4),str(990000+i).encode()):('X',10000.,10100.+i*10,0.,0.,10000) for i in range(11)}
        clock = dt.datetime.strptime(date if timely else '20261214','%Y%m%d').replace(hour=18,tzinfo=b.collect.KST)
        tr.append(days,row,prices,clock)
    return days


class TrackingTests(unittest.TestCase):
    def test_forward(self):
        days=[]
        dates=sessions()[-21:]
        for i, day in enumerate(dates):
            row=basket(day,b.next_open(day))
            prices={tr.identity(s):('A',100.,100.+i,0.,0.,100) for s in row['stocks']}
            if i==1:
                lost = tr.identity(row['stocks'][1])
                prices[lost]=None
                row['stocks'][1]=basket(day,b.next_open(day),[10])['stocks'][0]
                prices[tr.identity(row['stocks'][1])]=('A',100.,102.,0.,0.,100)
                prices[tr.identity(row['stocks'][3])]=('A',100.,105.,0.,0.,50)
                prices[tr.identity(row['stocks'][4])]=('A',125.,125.,0.,0.,125)
            if i==2:
                prices[tr.identity(row['stocks'][2])]=('B',100.,1.,0.,0.,1)
            tr.append(days,row,prices,dt.datetime(2026,12,14,8,tzinfo=b.collect.KST))
            s=days[0]['stocks'][0]
            self.assertEqual(s['returns'], [t/100 if i>=t else None for t in tr.TERMS])
        start=days[0]['stocks']
        self.assertEqual(start[1]['returns'],['missing']*5)
        self.assertEqual(start[2]['returns'],[.01]+['missing']*4)
        self.assertEqual(start[3]['opening'],50)
        self.assertEqual(start[3]['returns'][0],.05)
        self.assertAlmostEqual(start[4]['returns'][1],103/125-1)
        self.assertFalse(days[-2]['timely'])
        self.assertTrue(days[-1]['timely'])
        self.assertEqual(days[-1]['stocks'][0]['returns'],[None]*5)
        with self.assertRaises(ValueError):
            tr.append(days,days[-1],{},b.collect.today())

    def test_snapshot(self):
        days=sample_history()
        public=tr.public_days(days)
        self.assertEqual(len(public),60)
        self.assertNotIn('_segment', str(public))
        self.assertNotIn('_basis', str(public))
        self.assertEqual([s['previous'] for s in public[-1]['stocks']], [3,1,2,4,5,6,7,8,9,0])
        self.assertEqual(public[-21]['stocks'][0]['returns'][-1],.01)
        self.assertIsNone(public[-20]['stocks'][0]['returns'][-1])
        self.assertFalse(any(d['timely'] for d in public))
        class Temp:
            def __init__(self):
                self.assets={}
            def write(self,label,key,obj):
                self.payload=obj
                self.assets[label+'-1-'+'a'*64+'.es1']=1
            def read(self,label,key):
                return self.payload
        archive=Temp()
        sources={'20261211':'snapshot'}
        self.assertEqual(tr.restore(archive,'',sources,'20261211'),([],61,None))
        tr.save(archive,'',sources,days,'now')
        restored,n,when=tr.restore(archive,'',sources,'20261214')
        self.assertEqual((restored,n,when),(days,1,'now'))
        self.assertEqual(tr.restore(archive,'',sources,'20261211')[1],0)
        with self.assertRaises(ValueError):
            tr.restore(archive,'',{'20261211':'other'},'20261211')
        # On the next close, mark yesterday's stocks even if they leave the TOP 10.
        row=basket('20261214','20261215')
        prices={tr.identity(s):('X',100.,101.,0.,0.,100) for s in days[-1]['stocks']+row['stocks']}
        tr.append(restored,row,prices,dt.datetime(2026,12,15,9,tzinfo=b.collect.KST))
        self.assertEqual(tr.public_days(restored)[-2]['stocks'][-1]['returns'][0],.01)
        self.assertFalse(restored[-1]['timely'])

    @patch('builtins.print')
    def test_upgrade(self,_):
        key = rsa.generate_private_key(65537,3072)
        report = dict(version=tr.VERSION,days=tr.public_days(sample_history()),generated='2026-12-11T18:23:00+09:00')
        new = b.encode(dict(version=tr.VERSION,date='20261211',recipient='a'*64,packet=b.seal(report,key.public_key())))
        old = b.encode(dict(version=b.VERSION,date='20261211',recipient='a'*64,packet=b.seal({},key.public_key())))
        self.assertEqual(pub.validate(new)['version'],tr.VERSION)
        def existing(raw):
            return dict(content=b.base64.b64encode(raw).decode(),sha='prev')
        with patch.object(pub,'api',side_effect=[existing(old),dict(content=dict(path='b-latest.json'))]) as calls:
            pub.publish(new)
            self.assertEqual(calls.call_count,2)
        with patch.object(pub,'api',return_value=existing(new)) as calls:
            pub.publish(new)
            self.assertEqual(calls.call_count,1)
            with self.assertRaises(ValueError):
                pub.publish(old)


if __name__ == '__main__':
    unittest.main()
