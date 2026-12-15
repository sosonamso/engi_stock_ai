import datetime as dt
import json,unittest
from unittest.mock import patch
import numpy as np
import forward as f
from rebound import portfolio

class Store:
    def __init__(self):self.assets={};self.files={}
    def read(self,label,key):return self.files[label]
    def write(self,label,key,content):
        assert label not in self.files
        self.assets[label+'-123-'+'a'*64+'.es1']=1
        self.files[label]=content

class Tests(unittest.TestCase):
    def setUp(self):
        self.keys=[(0,('%06d'%j).encode()) for j in range(12)]
        self.obj=dict(date='20261214',dates=['20261211','20261214'],latest=dict(
            date='20261214',entry='20261215',above=2,total=12,allow=False,timely=True,
            stocks=[{'code':k[1].decode()} for k in self.keys[:10]]),
            stocks={k[1].decode():[100,[i+1,[55],.06],[13-i,[90 if i in (0,5,10,11) else 89]],[]]
                for i,k in enumerate(self.keys)})
        self.store=Store()
        self.names={k:'demo' for k in self.keys}
        self.px={k:('A',100,100,102,98,100) for k in self.keys}
        self.clock=dt.datetime(2026,12,15,8,59,tzinfo=f.b.collect.KST)
        self.frames=[(self.frame('20261211',3),self.names),(self.frame('20261214',2),self.names)]
    def frame(self,d,n):
        x=np.zeros((12,50));x[:n,20]=.01
        return d,self.px,self.keys,x,None
    def save(self):
        with patch.object(f.b,'latest_frames',return_value=(self.frames,None,None)),patch.object(f.b.collect,'today',return_value=self.clock):
            return f.update(self.store,'test',self.obj,lambda frames,obj:[])
    def test_trio(self):
        a=self.save();sig=a['next']
        v=[dict(x) for x in sig['primary'][:3]]
        sig.update(allow=True,gate=False,vGate=True,vcp=v)
        px=self.px.copy()
        for n in range(1,6):
            for k in self.keys:px[k]=('A',100,100+n,120,98,100)
            f.settle(a,str(20261214+n),px)
            if n==1:
                self.assertEqual(len(a['trio']['lots']),2)
                self.assertEqual(a['base'],a['combo'])
                self.assertEqual(a['base']['exits'],10)
            self.assertEqual(a['vTrades'],2 if n==5 else 0)
        self.assertEqual(a['vWins'],2)
        self.assertEqual(len(a['history'][-1]['vResults']),2)
    def test_pattern(self):
        fs=[]
        for j in range(225):
            frame=self.frame(str(20261000+j) if j<224 else self.obj['date'],12)
            x=frame[3];x[-1,4]=1;x[-1,25]=.45;x[-1,26]=-.01;x[-1,41]=.5
            if j==224:x[-1,26]=.03;x[-1,40]=2
            c=100+j*.2;w=max(1,(225-j)*.4)
            fs.append(((frame[0],{k:('A',c,c,c+w,c-w,c) for k in self.keys},*frame[2:]),self.names))
        self.assertEqual([v['code'] for v in f.vcp_candidates(fs,self.obj)],['000011'])
        fs[-1][0][3][-1,40]=1
        self.assertFalse(f.vcp_candidates(fs,self.obj))
    def test_lock(self):
        a=self.save();sig=a['next']
        self.assertTrue(sig['gate'] and sig['oversold'] and sig['timely'])
        self.assertEqual([s['rank'] for s in sig['watch']],[1,6,11,12])
        self.clock=self.clock.replace(hour=10);self.obj['stocks']={}
        self.assertEqual(self.save(),a)
        self.assertEqual(len(self.store.assets),1)
        self.px[self.keys[0]]=('A',129,130,135,125,129)
        self.px[self.keys[5]]=('A',100,110,111,95,100)
        f.settle(a,'20261215',self.px)
        self.assertEqual(a['history'][0]['events'][0][1],'gap')
        self.assertEqual((a['trades'],a['wins'],a['base']['nav']),(2,1,f.START))
        self.assertAlmostEqual(a['combo']['nav']-f.START,a['profit'],delta=1)
        self.assertEqual(a['history'][0]['results'][1]['code'],'000010')
    def test_late(self):
        self.clock=self.clock.replace(hour=9,minute=0)
        a=self.save();self.assertFalse(a['next']['timely'])
        f.settle(a,'20261215',self.px);f.settle(a,'20261216',self.px)
        self.assertEqual((a['trades'],a['missed']),(0,2))
    def test_recovery(self):
        a=self.save();self.obj['date']='20261216'
        self.obj['dates']=['20261215','20261216']
        self.obj['latest'].update(date='20261216',entry='20261217')
        self.frames=[(self.frame('20261215',1),self.names),(self.frame('20261216',2),self.names)]
        self.clock=self.clock.replace(day=17)
        b=self.save()
        self.assertFalse(b['next']['gate'])
        self.assertEqual([h['kind'] for h in b['history']],['signal','late'])
        self.assertEqual((b['trades'],b['missed']),(2,1))
    def test_parity(self):
        state=self.save();sig=state['next']
        sig.update(allow=True,gate=False)
        px=self.px.copy()
        px[self.keys[0]]=('A',100,92,105,90,100)
        px[self.keys[1]]=('A',100,120,125,91,100)
        f.settle(state,'20261215',px)
        self.assertEqual(state['combo'],state['base'])
        self.assertEqual(state['base']['exits'],1)
        f.settle(state,'20261216',self.px)
        self.assertEqual(state['base']['exits'],2)
        self.assertEqual(state['base']['lots'][0]['code'],'000002')
        # Match the historical engine on an identical B entry and full target exit.
        quotes={k:('A',100,115,116,99,100) for k in self.keys}
        stream=[('20261214',self.px,[(k,.06) for k in self.keys[:10]],{}),('20261215',quotes,[],{})]
        acc=f.account();f.step(acc,'20261215',quotes,sig,False)
        self.assertAlmostEqual(100*(acc['nav']/f.START-1),portfolio(stream,0,1)[0][0],places=7)

if __name__=='__main__':unittest.main()
