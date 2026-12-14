"""Walk-forward swing comparisons and a separate chronological strategy holdout."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from swing_sim import account,matched,RULES,WIDTHS
from swing_learn import train

PERIODS={'dev':('20190101','20221231'),'test':('20230101','20251231'),
         'recent':('20260101','20261211'),'all':('20190101','20261211')}
GATES=('any','avoid','wide','trend')
SCORERS=('ridge','all50','logitC','logitD','xgbD','lgbD','catD','blend')
H=hashlib.sha256()

def emit(name,x):
    def conv(v):
        if isinstance(v,dict):return {k:conv(a) for k,a in v.items()}
        if isinstance(v,(tuple,list)):return [conv(a) for a in v]
        if isinstance(v,(np.floating,float)):return round(float(v),8)
        if isinstance(v,np.integer):return int(v)
        return v
    row=json.dumps([name,conv(x)],allow_nan=False,separators=(',',':'))
    H.update((row+'\n').encode())
    print('SW_RESULT',row,flush=True)


class Research:
    def __init__(self):
        self.dates,ptr,meta=json.loads(Path('days.json').read_text())
        self.env=(np.load('bars.npy'),self.dates)
        self.rows=np.load('rows.npy',mmap_mode='r')
        self.xx=np.load('z.npy',mmap_mode='r')
        self.reg=np.load('market.npy')
        pos={d:i for i,d in enumerate(self.dates)}
        self.signal={pos[day]:(i,slice(ptr[i],ptr[i+1])) for i,(day,*_) in enumerate(meta) if day>='20190101'}
        self.cache={};self.series={};self.pred={}
        self.eligible={};cover={}
        for k,(i,sl) in self.signal.items():
            br,long,ret=self.reg[i,:3]
            gates=(True,not(br<.4 and long<.4),br>=.5,br>=.5 and ret>0 and long>=.5)
            self.eligible[k]=gates
            y=self.dates[k][:4];a=cover.setdefault(y,[0]*7)
            a[0]+=sl.stop-sl.start
            a[1]+=int(np.isfinite(self.rows[sl,2]).sum())
            for j,flag in enumerate(gates):a[2+j]+=int(flag)
            a[6]+=int(np.isfinite(self.rows[sl,2]).any())
        emit('coverage',cover)

    @staticmethod
    def rank(x):
        return np.argsort(np.argsort(x,kind='stable'),kind='stable')/max(len(x)-1,1)

    def orders(self,model,gate='any',sector=0):
        tag=(model,gate,sector)
        if tag in self.cache:return self.cache[tag]
        if gate!='any':
            base=self.orders(model,'any',sector)
            self.cache[tag]={i:ids for i,ids in base.items() if self.eligible[i][GATES.index(gate)]}
            return self.cache[tag]
        order={}
        for t,(j,sl) in self.signal.items():
            v=self.rows[sl]
            score=v[:,3]
            if model=='all50':score=v[:,4]
            if model not in ('ridge','all50'):
                if model=='blend':
                    pp=sum(self.pred[n][sl] for n in ('xgbD','lgbD','catD'))/3
                else:
                    if model not in self.pred:
                        self.pred[model]=np.load(model+'.npy',mmap_mode='r')
                    pp=self.pred[model][sl]
                # Timeout payoff assumed zero in the ranking proxy only.
                net=pp[:,1]-(.5 if model=='logitC' else 7/15)*pp[:,2]
                score=.5*self.rank(score)+.5*self.rank(net)
            z=self.xx[sl]
            if sector:
                score=self.rank(score)+.25*np.nan_to_num(v[:,2])
            take=np.lexsort((-z[:,44],-score))[:10]
            order[t]=v[take,0].astype(int).tolist()
        self.cache[tag]=order
        return order

    def account(self,key,period,**kw):
        label=(key,period)
        if not kw and label in self.series:return self.series[label]
        model,gate,sector,rule=key.split('/')
        order=self.orders(model,gate,int(sector))
        result=account(self.env,order,rule,*PERIODS[period],**kw)
        if not kw:self.series[label]=result
        return result

    def report(self,keys,phase,periods=tuple(PERIODS)):
        for key in keys:
            emit(phase+' '+key,{p:self.account(key,p) for p in periods})

    def run(self):
        # 1. Two possible interpretations of the legacy daily top ten.
        base='ridge/any/0/H10';D='ridge/any/0/D'
        self.report([base,D],'baseline')
        emit('rolling',{p:self.account(base,p,rolling=True) for p in PERIODS})
        # 2. Screens, no changes to exit or sizing.
        self.report(['ridge/'+g+'/0/'+r for g in GATES[1:] for r in ('H10','D')],'gate')
        # 3. Target-before-stop models with year-by-year training cutoffs.
        train(['logit'],['C','D'])
        self.report(['logitC/any/0/C','logitC/any/0/D','logitD/any/0/D'],'logistic')
        # 4. Same entries diagnostic and cash-constrained accounts.
        for p in ('dev','test','recent','all'):
            emit('matched '+p,matched(self.env,self.orders('ridge'),*PERIODS[p]))
        self.report(['ridge/any/0/'+r for r in RULES if r not in ('D','H10')],'exit')
        # 5. Isolate the effect of prior industry strength.
        self.report(['ridge/any/1/D','logitD/any/1/D'],'sector')
        # 6. Boosted models, identical D label and entry policy.
        train(['xgb','lgb','cat'],['D'])
        self.report([model+'/any/0/D' for model in ('all50','xgbD','lgbD','catD','blend')],'models')
        # The grid is fixed. Select on 2019-22 net CAGR alone. No holdout statistic enters selection.
        keys=[f'{m}/{g}/{s}/{r}' for m in SCORERS for g in GATES for s in (0,1) for r in RULES]
        ranking=sorted(keys,key=lambda key:-self.account(key,'dev')['cagr'])
        winner=ranking[0]
        bestD=next(k for k in ranking if k.endswith('/D'))
        emit('selection',[len(keys),winner,bestD])
        self.report(ranking[:12],'shortlist')
        self.report(['/'.join(winner.split('/')[:3])+'/'+r for r in RULES],'chosen_exit')
        emit('chosen_matched',matched(self.env,self.orders(winner.split('/')[0],winner.split('/')[1],int(winner.split('/')[2])),*PERIODS['test']))
        for label,key in [('chosen',winner),('dselect',bestD),('standard',D)]:
            self.report([key],label)
            emit('stress '+label,{n:{p:self.account(key,p,**kw) for p in ('test','recent','all')} for n,kw in [
                ('extra10',dict(slippage=.001)),('extra30',dict(slippage=.002)),('extra40',dict(slippage=.0025)),
                ('late',dict(lag=2)),('loss100',dict(cut=1.)),('flat',dict(cut=0.))]})
        # Retrospective maximum clearly separated from the locked decision above.
        alltime=sorted(keys,key=lambda k:-self.account(k,'all')['cagr'])
        self.report(alltime[:5],'retrospective')
        print('SW_COMPLETE',H.hexdigest(),flush=True)

if __name__=='__main__':
    try:
        Research().run()
    except Exception as exc:
        import traceback
        print('STUDY_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
