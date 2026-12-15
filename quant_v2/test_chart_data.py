import unittest
from unittest.mock import Mock
import chart_data as c

class TestChart(unittest.TestCase):
    def test_prices_and_breaks(self):
        k=(0,b'005930')
        days=['20261210','20261211','20261214']
        frames=[((d,{k:(seg,50,51,52,49,100,104,98,102,3000,-1)}),{}) for d,seg in zip(days,'abb')]
        store=Mock()
        store.read.side_effect=[{'rows.csv':b'005930,20261211,3000,0,-400,1\n'},
            {'flow.csv':b'ticker,date,acml_vol,frgn_ntby_qty,gigwan,program\n000001,20261214,100,12,-12,0\n'}]
        flow=c.flows(store,'',days)
        points={d:{} for d in days}
        points[days[-1]][k]=61
        ranks={d:{} for d in days}
        ranks[days[-1]][k]=3
        allow={d:int(i==2) for i,d in enumerate(days)}
        self.assertEqual(c.series(frames,k,flow,points,ranks,allow),[[],[
            [100,104,98,102,3000,0,-400,None,-1,0],[100,104,98,102,3000,None,None,61,3,1]]])
        frames[1][0][1][k]=None
        self.assertEqual(len(c.series(frames,k,flow,points,ranks,allow)[1]),1)

if __name__=='__main__': unittest.main()
