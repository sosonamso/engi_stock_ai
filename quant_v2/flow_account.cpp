// Long-only portfolio for rank replacement and recycling released capital.
// The control path reproduces trail_account.cpp before any intervention.
// At the close only held names with a fresh, valid rank can be nominated.
// Ordinary slots are sized first. Later buys are cash-only, including residuals.
#include <algorithm>
#include <cmath>
#include <array>
using std::min;
using std::max;
struct Lot {
    int sid, age, start, pending, first, stage, pieces;
    double segment, basis, principal, cost, mark, stop, qty, left;
    double paid, peak, first_price;
    bool frozen, extra;
};
extern "C" int flow_account(int n,int m,const double *bars,const double *tax,
        const int *orders,const double *atr,const double *cap,const int *ranks,int start,int end,
        int threshold,double fraction,double second,double distance,int winner_days,
        int minage,int below,int confirm,int reserve,double size,double floor_weight,
        int limited,double slip,double cut,double *curve,double *flows,double *trace) {
    constexpr double fee=.00015;
    std::array<Lot,20> lots{};
    int count=0,trades=0,previous_sale=-1;
    double cash=1e8,nav=cash,credit=0.;
    if(start<0 || end>=n || start>end || winner_days<20 || reserve<0 || reserve>10
        || confirm<1 || confirm>2 || size<0 || size>.1 || floor_weight>size)return -1;
    for(int t=start;t<=end;++t) {
        double *f=flows+16*(t-start);
        const int signal=t-1;
        int active=0;
        for(int i=0;i<count;++i)active+=(lots[i].pieces==0);
        int slots=std::max(0,10-count);
        int capacity=std::min(10-active,10+reserve-count);
        if(capacity<0 || active>10 || count>10+reserve)return -8;
        if(signal>=start && cap[signal]>0 && capacity>0 && cash>0) {
            double pool=min(cash,max(0.,nav-(nav-cash)));
            double normal=slots ? min(nav/10,pool/slots) : 0.;
            int opened=0;
            for(int k=0;k<10 && opened<capacity && cash>0;++k) {
                int s=orders[signal*10+k];
                if(s<0 || s==previous_sale)continue;
                if(s>=m)return -2;
                bool held=false;
                for(int i=0;i<count;++i)if(lots[i].sid==s)held=true;
                if(held)continue;
                const double *b=bars+6*(t*m+s);
                if(!(b[0]==b[-6*m] && b[5]>0 && b[1]>0 && b[1]<=1.28*b[-6*m+2]))continue;
                if(!(atr[signal*m+s]>0))return -3;
                double width=min(.12,max(.04,2*atr[signal*m+s]));
                double unit=b[5]*(1+slip)*(1+fee);
                bool extra=(opened>=slots);
                double slot=extra ? size*nav : normal;
                // In the restricted case ordinary buys consume other cash first.
                // Extra entries draw from unspent net partial proceeds only.
                if(extra && limited)slot=min(slot,credit);
                double qty=std::floor(min(cash,slot)/unit);
                if(qty<1)continue;
                if(extra && qty*unit<floor_weight*nav)continue;
                ++opened;
                cash-=qty*unit;
                if(limited)credit=extra ? max(0.,credit-qty*unit) : min(credit,cash);
                f[0]+=qty*b[5];f[1]+=qty*unit-qty*b[5];
                if(extra){f[2]+=qty*b[5];f[3]+=1;}
                lots[count++]={s,0,t,0,-1,0,0,b[0],b[1],qty*b[5],qty*unit,1.,width,
                               qty,qty,0.,0.,0.,false,extra};
            }
        }
        if(cash<-.01 || count>10+reserve)return -4;
        f[4]=1-cash/nav;f[5]=count;f[6]=cash;
        double mtm=0;int keep=0;previous_sale=-1;
        for(int i=0;i<count;++i) {
            Lot p=lots[i]; ++p.age;
            const double *b=bars+6*(t*m+p.sid);
            p.frozen=p.frozen || b[0]!=p.segment;
            int reason=0;
            auto sale=[&](double q,double price,int why) {
                if(q<=0)return;
                const double factor=(why==4 ? (1-tax[t]-fee-slip) : (1-slip)*(1-fee-tax[t]));
                double money=p.principal*(q/p.qty)*price*factor;
                cash+=money;p.paid+=money;p.left-=q;
                f[7]+=1;
                double gross=p.principal*(q/p.qty)*price;
                if(why!=4)f[8]+=gross;
                else f[9]+=gross;
                f[10]+=gross-money;
                if(why==7){f[11]+=1;previous_sale=p.sid;}
                if(p.left>0){
                    f[12]+=money;
                    if(limited)credit+=money;
                }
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
                        p.stage=1;p.first=t;p.first_price=o>=goal-1e-10?o:goal;
                        double q=std::floor(p.qty*fraction+1e-10);
                        sale(q,p.first_price,2);
                    }
                    // Both preplaced profit orders can fill at one opening auction.
                    if(p.stage==1 && p.left>0 && second>0 && h>=1.30-1e-10) {
                        p.stage=2;
                        double q=std::floor(p.qty*second+1e-10);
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
                        p.peak=max(p.peak,h);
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
                              r,double(p.first),p.first_price,double(p.stage),double(p.pieces),
                              double(p.extra),p.principal,p.cost,p.paid};
                std::copy(row,row+15,trace+15*trades);
                ++trades;
            }
        }
        count=keep;nav=cash+mtm;
        if(!(nav>0) || !std::isfinite(nav))return -5;
        curve[t-start]=nav;
        f[13]=cash;
        // A sale at t+1 cannot finance a new order until t+2. No future bar
        // is consulted for either the sale decision or availability of a buyer.
        if(below>0 && cap[t]>0 && t+2<=end && count>=10) {
            int core=0;bool pending=false;
            for(int j=0;j<count;++j) {
                core+=lots[j].pieces==0;
                if(lots[j].pending)pending=true;
            }
            if(pending || (core<10 && count<10+reserve))continue;
            bool candidate=false;
            for(int k=0;k<10;++k) {
                int s=orders[t*10+k];if(s<0)continue;
                bool owned=false;
                for(int j=0;j<count;++j)if(lots[j].sid==s)owned=true;
                if(!owned){candidate=true;break;}
            }
            if(!candidate)continue;
            int idx=-1,worst=below;
            for(int j=0;j<count;++j) {
                const Lot &p=lots[j];
                if(p.frozen || p.stage || p.age<minage || p.age<confirm || p.age>=19)continue;
                int r=ranks[t*m+p.sid];
                if(r<=worst || (confirm==2 && ranks[(t-1)*m+p.sid]<=below))continue;
                worst=r;idx=j;
            }
            if(idx>=0){lots[idx].pending=7;f[14]=1;f[15]=worst;}
        }
    }
    if(count || std::abs(cash-nav)>.01)return -6;
    return trades;
}
