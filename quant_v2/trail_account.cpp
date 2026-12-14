// Long-only B. A partial sale releases cash next session. A slot stays occupied
// until the last unit leaves. Round each sale against ORIGINAL shares.
#include <algorithm>
#include <cmath>
#include <array>
using std::min;
using std::max;
struct Lot {
    int sid, age, start, pending, first, stage, pieces;
    double segment, basis, principal, cost, mark, stop, qty, left;
    double paid, peak, first_price;
    bool frozen;
};
extern "C" int trail_account(int n,int m,const double *bars,const double *tax,
        const int *orders,const double *atr,const double *cap,int start,int end,
        int threshold,double fraction,double second,double distance,int winner_days,
        int close_peak,int lag,double slip,double cut,double *out,double *curve,double *trace) {
    constexpr double fee=.00015;
    std::array<Lot,10> lots{};
    int count=0,trades=0,wins=0,stops=0,early=0,unknown=0,forced=0,trigger=0;
    int second_hits=0,partial=0,trails=0,targets=0,negative=0,sales=0,small=0;
    double cash=1e8,nav=cash,peak=nav,dd=0,avg=0,usage=0,life=0,loss=0,top=0;
    if(start<0 || end>=n || start>end || lag<1 || winner_days<20) return -1;
    for(int t=start;t<=end;++t) {
        int signal=t-lag;
        double budget=signal>=start ? cap[signal] : 0;
        int slots=10-count;
        if(budget>0 && slots && cash>0) {
            double pool=min(cash,max(0.,nav*budget-(nav-cash)));
            double slot=min(nav*budget/10,pool/slots);
            for(int k=0;k<10 && count<10 && slot>0;++k) {
                int s=orders[signal*10+k];
                if(s<0)continue;
                if(s>=m)return -2;
                bool held=false;
                for(int i=0;i<count;++i)if(lots[i].sid==s)held=true;
                if(held)continue;
                const double *b=bars+6*(t*m+s);
                if(!(b[0]==b[-6*lag*m] && b[0]==b[-6*m] && b[5]>0 && b[1]>0 && b[1]<=1.28*b[-6*m+2]))continue;
                if(!(atr[signal*m+s]>0))return -3;
                double width=min(.12,max(.04,2*atr[signal*m+s]));
                double unit=b[5]*(1+slip)*(1+fee);
                double qty=std::floor(min(cash,slot)/unit);
                if(qty<1)continue;
                cash-=qty*unit;
                lots[count++]={s,0,t,0,-1,0,0,b[0],b[1],qty*b[5],qty*unit,1.,width,
                               qty,qty,0.,0.,0.,false};
            }
        }
        if(cash<-.01 || count>10)return -4;
        usage+=1-cash/nav;
        double mtm=0;int keep=0;
        for(int i=0;i<count;++i) {
            Lot p=lots[i]; ++p.age;
            const double *b=bars+6*(t*m+p.sid);
            p.frozen=p.frozen || b[0]!=p.segment;
            int reason=0;
            auto sale=[&](double q,double price,int why) {
                if(q<=0)return;
                const double factor=(why==4 ? (1-tax[t]-fee-slip) : (1-slip)*(1-fee-tax[t]));
                double money=p.principal*(q/p.qty)*price*factor;
                cash+=money;p.paid+=money;p.left-=q;++sales;
                if(p.left==0)reason=why;
                else ++p.pieces;
            };
            if(p.frozen) {
                if(p.age>=(p.stage?winner_days:20) || t==end)
                    sale(p.left,p.mark*(1-cut),4);
            } else {
                double o=b[1]/p.basis,c=b[2]/p.basis,h=b[3]/p.basis,l=b[4]/p.basis;
                bool locked=(h==l && h<.72*p.mark && t!=end);
                if(!locked && p.pending) sale(p.left,o,p.pending);
                if(!locked && p.left>0) {
                    double goal=1+threshold/100.;
                    if(!p.stage && h>=goal-1e-10) {
                        ++trigger;
                        p.stage=1;p.first=t;p.first_price=o>=goal-1e-10?o:goal;
                        double q=std::floor(p.qty*fraction+1e-10);
                        small+=fraction>0 && q==0;
                        sale(q,p.first_price,2);
                    }
                    // Both preplaced profit orders can fill at one opening auction.
                    if(p.stage==1 && p.left>0 && second>0 && h>=1.30-1e-10) {
                        p.stage=2;++second_hits;
                        double q=std::floor(p.qty*second+1e-10);
                        small+=q==0;
                        sale(q,o>=1.30-1e-10?o:1.30,2);
                    }
                    if(p.left>0 && (p.age>=(p.stage?winner_days:20) || t==end))
                        sale(p.left,c,p.age>=(p.stage?winner_days:20)?3:6);
                }
                if(p.left>0 && !p.pending) {
                    // Peaks can only move up. Today's completed bar can signal a
                    // sale at the next open, never a retroactive intraday fill.
                    double line=1-p.stop;
                    if(p.stage) {
                        p.peak=max(p.peak,close_peak?max(c,p.first_price):h);
                        line=max(line,p.peak*(1-(distance<0?p.stop:distance)));
                    }
                    if(c<=line+1e-10)p.pending=p.stage?5:1;
                }
                p.mark=c;
            }
            if(p.left<0 || p.left>p.qty || (p.left==0)!=(reason>0))return -7;
            if(!reason) {
                lots[keep++]=p;
                mtm+=p.principal*(p.left/p.qty)*p.mark;
            } else {
                double r=p.paid/p.cost-1;
                double row[]={double(p.start),double(p.sid),p.qty,p.stop,double(t),double(reason),
                              r,double(p.first),p.first_price,double(p.stage),double(p.pieces)};
                std::copy(row,row+11,trace+11*trades);
                ++trades;
                wins+=r>0;avg+=r;life+=p.age;
                loss=min(loss,r);top=max(top,r);
                stops+=reason==1;early+=reason==1 && p.age<=5;
                targets+=reason==2;unknown+=reason==4;forced+=reason==6;trails+=reason==5;
                partial+=p.pieces>0;negative+=p.stage>0 && r<0;
            }
        }
        count=keep;nav=cash+mtm;
        if(!(nav>0) || !std::isfinite(nav))return -5;
        peak=max(peak,nav);dd=min(dd,nav/peak-1);
        curve[t-start]=nav;
    }
    if(count || std::abs(cash-nav)>.01 || sales<trades)return -6;
    double denom=max(1,trades);
    double ans[]={nav,dd,double(trades),wins/denom,avg/denom,life/denom,usage/(end-start+1),
                  double(stops),double(early),double(targets),double(unknown),double(forced),loss,top,
                  double(trigger),double(second_hits),double(partial),double(trails),double(negative),
                  double(sales),double(small)};
    std::copy(ans,ans+21,out);
    return 0;
}
