// B portfolio with one-day entry orders. Top ranks are fixed before any intraday tests.
// The previous simulator's cash, share rounding, stop, holding and delisting rules are retained.
#include <algorithm>
#include <cmath>
#include <array>
using std::min;
using std::max;
struct Lot {
    int sid,age,source;
    double segment,basis,principal,cost,mark,stop;
    bool frozen,pending,late;
};
extern "C" int entry_account(int n,int m,const double *bars,const double *tax,
        const int *orders,const double *atr,const double *cap,const double *levels,
        int start,int end,int lag,double slip,double cut,int permissive,
        double *out,double *curve,double *closed) {
    constexpr double fee=.00015;
    std::array<Lot,10> lots{};
    int count=0,trades=0,wins=0,stops=0,early=0,unknown=0,targets=0,forced=0;
    int offers=0,failed=0,ambiguous=0,openfill=0,latefill=0;
    double cash=1e8,nav=cash,peak=nav,dd=0,avg=0,usage=0,life=0,loss=0;
    if(start<0 || end>=n || start>end || lag<1) return -1;
    for(int t=start;t<=end;++t) {
        int signal=t-lag;
        double budget=signal>=start ? cap[signal] : 0;
        int slots=10-count, reserved=0;
        if(budget>0 && slots && cash>0) {
            double pool=min(cash,max(0.,nav*budget-(nav-cash)));
            double slot=min(nav*budget/10,pool/slots);
            for(int k=0;k<10 && reserved<slots && slot>0;++k) {
                const int source=signal*10+k, s=orders[source];
                if(s<0)continue;
                if(s>=m)return -2;
                bool held=false;
                for(int i=0;i<count;++i)if(lots[i].sid==s)held=true;
                if(held)continue;
                const double *b=bars+6*(t*m+s);
                if(!(b[0]==b[-6*lag*m] && b[0]==b[-6*m] && b[5]>0 && b[1]>0 && b[1]<=1.28*b[-6*m+2]))continue;
                if(!(atr[signal*m+s]>0))return -3;
                // Reserve a slot once eligible. Unfilled levels cannot fund lower ranks today.
                ++reserved; ++offers;
                double price=levels[source];
                if(!(price>0)) {++failed;continue;}
                if(price>b[3]*(1+1e-8) || price<b[4]*(1-1e-8))return -7;
                double w=min(.12,max(.04,2*atr[signal*m+s]));
                double nominal=price==b[1] ? b[5] : b[5]*price/b[1];
                double unit=nominal*(1+slip)*(1+fee);
                double qty=std::floor(min(cash,slot)/unit);
                if(qty<1){--reserved;--offers;continue;}
                bool late=(price<b[1]);
                openfill+=price==b[1];latefill+=price!=b[1];
                cash-=qty*unit;
                lots[count++]={s,0,source,b[0],price,qty*nominal,qty*unit,1.,w,false,false,late};
            }
        }
        if(cash<-.01 || count>10)return -4;
        usage+=1-cash/nav;
        double mtm=0;int keep=0;
        for(int i=0;i<count;++i) {
            Lot p=lots[i]; ++p.age;
            const double *b=bars+6*(t*m+p.sid);
            p.frozen=p.frozen || b[0]!=p.segment;
            double proceeds=0,price=0;int reason=0;
            if(p.frozen) {
                if(p.age>=20 || t==end) {
                    reason=4;proceeds=p.principal*p.mark*(1-cut)*(1-tax[t]-fee-slip);
                }
            } else {
                double o=b[1]/p.basis,c=b[2]/p.basis,h=b[3]/p.basis,l=b[4]/p.basis;
                bool locked=(h==l && h<.72*p.mark && t!=end);
                double line=1-p.stop,goal=1.15;
                // A limit buy after the open may follow the day's high. No retroactive profit.
                if(p.age==1 && p.late) {
                    if(h>=goal-1e-10 && c<goal-1e-10)++ambiguous;
                    o=1.;
                    if(!permissive)h=c;
                }
                if(!locked) {
                    if(p.pending){reason=1;price=o;}
                    else if(o>=goal-1e-10){reason=2;price=o;}
                    else if(h>=goal-1e-10){reason=2;price=goal;}
                    else if(p.age>=20 || t==end){reason=p.age>=20?3:6;price=c;}
                    else if(c<=line+1e-10)p.pending=true;
                    if(reason)proceeds=p.principal*price*(1-slip)*(1-fee-tax[t]);
                } else if(c<=line+1e-10)p.pending=true;
                p.mark=c;
            }
            if(!reason){lots[keep++]=p;mtm+=p.principal*p.mark;}
            else {
                ++trades;
                double r=proceeds/p.cost-1;
                wins+=r>0;avg+=r;loss=min(loss,r);life+=p.age;
                stops+=reason==1;early+=reason==1 && p.age<=5;
                targets+=reason==2;unknown+=reason==4;forced+=reason==6;
                cash+=proceeds;
                closed[3*p.source]=r;closed[3*p.source+1]=reason;closed[3*p.source+2]=p.age;
            }
        }
        count=keep;
        nav=cash+mtm;
        if(!(nav>0) || !std::isfinite(nav))return -5;
        peak=max(peak,nav);dd=min(dd,nav/peak-1);
        curve[t-start]=nav;
    }
    if(count || std::abs(cash-nav)>.01 || trades+failed!=offers || openfill+latefill!=trades)return -6;
    double denom=max(1,trades);
    double ans[]={nav,dd,double(trades),wins/denom,avg/denom,life/denom,usage/(end-start+1),
                  double(stops),double(early),double(targets),double(unknown),double(forced),loss,
                  double(offers),double(failed),double(ambiguous),double(openfill),double(latefill)};
    std::copy(ans,ans+18,out);
    return 0;
}
