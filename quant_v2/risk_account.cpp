// Daily, long only. Prices are linked adjusted open/close/high/low and nominal open.
#include <algorithm>
#include <cmath>
#include <array>
#include <vector>
using std::min;
using std::max;
struct Lot {
    int sid, age;
    double segment, basis, principal, cost, mark, stop;
    bool frozen; int pending;
};
extern "C" int simulate(int n, int m, const double *bars, const double *tax,
        const int *orders, const double *atr, const double *strength, const double *cap,
        int start, int end, double target, double width, int delay, int close_stop, int learned,
        double risk, double slip, double cut, int lag, double *out, double *curve) {
    constexpr double fee=.00015;
    std::array<Lot,10> lots{};
    int count=0,trades=0,wins=0,stops=0,early=0,unknown=0,targets=0,model=0,forced=0;
    double cash=1e8,nav=cash,peak=nav,dd=0,avg=0,usage=0,life=0,sw=0,worst=0,loss=0;
    if(start<0 || end>=n || start>end || lag<1) return -1;
    for(int t=start;t<=end;++t) {
        int signal=t-lag;
        double budget=signal>=start ? cap[signal] : 0;
        int slots=10-count;
        if (budget>0 && slots && cash>0) {
            double pool=min(cash,max(0.,nav*budget-(nav-cash)));
            double slot=min(nav*budget/10,pool/slots);
            for (int k=0;k<10 && count<10 && slot>0;++k) {
                int s=orders[signal*10+k];
                if (s<0) continue;
                if (s>=m) return -2;
                bool held=false;
                for(int i=0;i<count;++i) if(lots[i].sid==s) held=true;
                if (held) continue;
                const double *b=bars+6*(t*m+s);
                if(!(b[0]==b[-6*lag*m] && b[0]==b[-6*m] && b[5]>0 && b[1]>0 && b[1]<=1.28*b[-6*m+2])) continue;
                double w=width>=0 ? width : min(.12,max(.04,-width*atr[signal*m+s]));
                if(width<0 && !(atr[signal*m+s]>0)) return -3;
                double allocation=risk>0 ? min(slot,nav*risk/w) : slot;
                double unit=b[5]*(1+slip)*(1+fee);
                double qty=std::floor(min(cash,allocation)/unit);
                if(qty<1) continue;
                cash-=qty*unit;
                lots[count++]={s,0,b[0],b[1],qty*b[5],qty*unit,1.,w,false,false};
                sw+=w;
            }
        }
        if(cash<-.01) return -4;
        usage+=1-cash/nav;
        double mtm=0;
        int keep=0;
        for (int i=0;i<count;++i) {
            Lot p=lots[i];
            ++p.age;
            const double *b=bars+6*(t*m+p.sid);
            p.frozen=p.frozen || b[0]!=p.segment;
            double proceeds=0,price=0;
            int reason=0;
            if(p.frozen) {
                if(p.age>=20 || t==end) {
                    reason=4;
                    proceeds=p.principal*p.mark*(1-cut)*(1-tax[t]-fee-slip);
                }
            } else {
                double o=b[1]/p.basis,c=b[2]/p.basis,h=b[3]/p.basis,l=b[4]/p.basis;
                bool locked=(h==l && h<.72*p.mark && t!=end);
                bool armed=(p.age>delay && p.stop>0);
                double line=1-p.stop,goal=1+target;
                if(!locked) {
                    if (p.pending) {reason=p.pending;price=o;}
                    else if(armed && !close_stop && o<=line+1e-10) {reason=1;price=o;}
                    else if(o>=goal-1e-10) {reason=2;price=o;}
                    else if(armed && !close_stop && l<=line+1e-10) {reason=1;price=line;}
                    else if(h>=goal-1e-10) {reason=2;price=goal;}
                    else if(p.age>=20 || t==end) {reason=p.age>=20?3:6;price=c;}
                    else if(armed && close_stop && c<=line+1e-10) p.pending=1;
                    else if(learned && p.age>=3 && strength[t*m+p.sid]<.30) p.pending=5;
                    if(reason) proceeds=p.principal*price*(1-slip)*(1-fee-tax[t]);
                } else if(armed && (close_stop ? c : l)<=line+1e-10) p.pending=1;
                p.mark=c;
            }
            if(!reason) {
                lots[keep++]=p;
                mtm+=p.principal*p.mark;
            } else {
                ++trades;
                double r=proceeds/p.cost-1;
                wins+=r>0;avg+=r;life+=p.age;loss=min(loss,r);
                stops+=reason==1;early+=reason==1 && p.age<=5;
                targets+=reason==2;unknown+=reason==4;model+=reason==5;forced+=reason==6;
                cash+=proceeds;
            }
        }
        count=keep;
        double old=nav;nav=cash+mtm;
        if(!(nav>0) || !std::isfinite(nav)) return -5;
        worst=min(worst,nav/old-1);
        peak=max(peak,nav);dd=min(dd,nav/peak-1);
        curve[t-start]=nav;
    }
    if(count || std::abs(cash-nav)>.01) return -6;
    double denom=max(1,trades);
    double ans[]={nav,dd,double(trades),wins/denom,avg/denom,life/denom,usage/(end-start+1),
         double(stops),double(early),double(targets),double(unknown),double(model),double(forced),
         sw/denom,worst,loss};
    std::copy(ans,ans+16,out);
    return 0;
}
