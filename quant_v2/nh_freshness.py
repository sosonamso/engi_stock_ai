"""Read-only, aggregate regular-session coverage probe for Namuh."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nh_plug as nh
import nh_stage as stage
import investor_input as flow
import posting
import collect


def main():
    now=collect.today()
    day=posting.target(now)
    print('NH_TARGET',day,'KST',now.strftime('%Y%m%d-%H%M'))
    items=nh.roster()
    q=nh.Quotes()
    anchors=nh.sample_codes(items)
    # Scratch process only; do not write to the sealed investor archive.
    flow.DATES=set(collect.dates(flow.START,now.strftime('%Y%m%d')))-collect.CLOSED
    for code in anchors:
        status,rows=flow.series(q,code)
        print('NH_FLOW',items[code][0],status,'latest',max((d for d,*_ in rows),default='none'),
              'target',sum(d==day for d,*_ in rows))
    def probe(code):
        item=items[code]
        c=Counter(total=1,halted=int(item[2]))
        try:
            daily=q.fetch(code,'currentDaily',10)
            bar=stage.by_date(daily['Output_0'],day)
            if not bar:
                c['absent']+=1
                return c
            c['dated']+=1
            if stage.number(bar['acml_vol'])>0:
                series=q.fetch(code,'period',10)
                candle=stage.by_date(series.get('Output_1',[]),day)
                if candle:
                    c['period']+=1
                    c['same']+=int(stage.number(bar['stck_clpr'])==stage.number(candle['stck_prpr']))
                    if not stage.number(candle.get('stck_sdpr') or 0):
                        c['no_basis']+=1
                if stage.number(bar['acml_tr_pbmn'])==0:
                    c['zero_amount']+=1
            else:
                series={}
            row=stage.make_row(day,code,item,daily,series)
            c['valid']+=1
            c['turnover_unverified']+=int(row.get('NH_TURNOVER_STATUS')=='UNVERIFIED')
            c['shares']+=int(bool(row.get('LIST_SHRS')))
            if row['ACC_TRDVOL']:
                extended=stage.by_date(q.fetch(code,'currentDaily',10,all_hours=True)['Output_0'],day)
                investor=next((x for x in q.fetch(code,'currentInvestor',20)['Output_0']
                               if nh.trading_date(x.get('bsop_date1'))==day),None)
                if extended and investor:
                    v=stage.number(investor['acml_vol'])
                    c['compared']+=1
                    c['date2_equal']+=int(nh.trading_date(investor.get('bsop_date2'))==day)
                    c['same_close']+=int(stage.number(investor['stck_prpr'])==row['TDD_CLSPRC'])
                    c['regular_equal']+=int(v==row['ACC_TRDVOL'])
                    c['all_hours_equal']+=int(v==stage.number(extended['acml_vol']))
        except (ArithmeticError,KeyError,TypeError,ValueError,nh.Unavailable) as e:
            reason=str(e)
            safe=('integer','amount','turnover unit','array','duplicate','missing day','ohlcv',
                  'instrument','period close','no reference','difference','basis','share count','QUOTE_EMPTY')
            c[reason if reason in safe else type(e).__name__]+=1
        return c
    with ThreadPoolExecutor(max_workers=5) as pool:
        first=sorted(set(items)-set(anchors))[:100]
        for name,codes in [('anchors',anchors),('first',first)]+[
            (m,sorted(k for k,v in items.items() if v[0]==m and not v[2])[::30]) for m in nh.SLOTS.values()]:
            out=Counter()
            for c in pool.map(probe,codes):
                out.update(c)
            print('NH_CHECK',name,dict(out),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('NH_CHECK_FAILED',type(exc).__name__)
        sys.exit(1)
