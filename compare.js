// Fixed public aggregates and the optional private forward comparison.
// This module never reads a trade, a credential, account inputs or a remote endpoint.
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const keys = ['base','trim','mlp','lstm','edge'];
  const titles = {base:'기존 B',trim:'비중 축소',mlp:'MLP',lstm:'LSTM',edge:'기대손익'};
  const numbers = {base:'01',trim:'02',mlp:'03',lstm:'03',edge:'04'};
  const notes = {
    base:'시장 조건을 통과하면 B 순서로 10개를 검토합니다. 신규 한도는 종목당 10%입니다.',
    trim:'B 순서를 유지하고 최근 14일의 평균 변동폭(ATR)을 종가로 나눈 값이 큰 두 종목의 신규 한도만 5%로 줄입니다.',
    mlp:'시장 전체에서 학습한 MLP로 진입일을 정합니다. B 후보의 최고 점수가 0.60 이상인 날에 변동성이 큰 두 종목을 빼고 B 순서를 유지합니다.',
    lstm:'최근 60거래일을 5일씩 묶은 차트까지 학습한 LSTM으로 진입일을 정합니다. 최고 점수가 0.60 이상인 날에 변동성이 큰 두 종목을 제외합니다.',
    edge:'과거 B 후보만 학습한 LSTM으로 예상 수익 기여에서 손실 기여를 뺍니다. 이 값이 큰 5개를 우선하고, 종목당 10%와 최대 10종목 한도는 유지합니다.'
  };
  const dates = {main:'2022.01 ~ 2026.12.14',full:'2019.01 ~ 2026.12.14',
    early:'2019.01 ~ 2021.12',pre:'2022.01 ~ 2025.12',late:'2024.01 ~ 2026.12.14'};
  const scenarios = {
    std:'다음 시가 진입 · 수수료, 세금과 체결비용 차감 · +15% 전량 익절',
    late:'같은 종목을 원래 진입일보다 한 거래일 늦은 시가에 매수합니다.',
    cost:'편도 슬리피지를 0.05%에서 0.20%로 높이고, 고가가 익절선을 0.20% 더 넘어야 체결된다고 봅니다.',
    hard:'하루 지연과 체결비용 상승을 함께 적용하고, 가격이 단절된 보유 종목은 원금 전액 손실로 가정합니다.',
    mature:'기간이 끝날 때까지 매수 후 20거래일을 확보할 수 있는 진입만 허용합니다.'
  };
  function el(tag,text='',cls=''){
    const e=document.createElement(tag);
    e.className=cls;
    e.textContent=text;
    return e;
  }
  function add(box,...nodes){box.append(...nodes);return box}
  function btn(text,fn,cls=''){
    const b=el('button',text,cls);
    b.type='button'; b.onclick=fn; return b;
  }
  const num=n=>Math.round(n).toLocaleString('ko-KR');
  const won=n=>num(n)+'원';
  const day=s=>s.slice(0,4)+'.'+short(s);
  const short=s=>s.slice(4,6)+'.'+s.slice(6,8);
  const clock=s=>short(s)+' '+s.slice(8,10)+':'+s.slice(10,12);
  const pct=(n,sign=false)=>n==null?'—':(sign&&n>0?'+':'')+n.toFixed(2)+'%';
  const pc=n=>pct(n*100,true);
  const amount=n=>(n>0?'+':'')+won(n);
  const diff=n=>(n>0?'+':'')+n.toFixed(2)+'%p';
  const pos=n=>n>0?'fc-pos':n<0?'fc-neg':'';
  const tag=(label,text,cls='')=>add(el('div'),el('small',label),el('b',text,cls));
  const panel=title=>add(el('section','','card fc-panel'),el('h3',title));
  const same=(a,b)=>Array.isArray(a)&&a.length===b.length&&a.every((v,i)=>v===b[i]);
  const vec=(arr,ok)=>Array.isArray(arr)&&arr.length===10&&arr.every(v=>Number.isFinite(v)&&ok(v));
  const finite=n=>Number.isFinite(n)&&n>=0;
  const row=(left,right,cls='')=>add(el('div','','fc-line'),el('span',left),el('b',right,cls));
  const detail=(heading,paragraph)=>add(el('details','','card fc-method'),el('summary',heading),el('p',paragraph));
  function label(k){
    return add(el('span','','fc-label'),el('small',numbers[k]),el('b',titles[k]));
  }
  function validation(d,p){
    const c=p.comparison,n=c.next,a=d.latest,f=n.forecast;
    const codes=a.stocks.map(s=>s.code);
    if(c.version!=='engistock.four.1'||c.capital!==1e8||n.cap!==.05||n.threshold!==.60||
      n.date!==d.date||n.entry!==a.entry||n.allow!==a.allow||n.sourceStamp!==p.next.stamp||
      !/^20\d{12}$/.test(n.stamp)||!/^20\d{6}$/.test(n.cutoff)||n.cutoff.slice(0,4)>=n.date.slice(0,4)||
      (n.confirmed!==undefined&&(!/^20\d{12}$/.test(n.confirmed)||n.confirmed<d.date+'153000'))||
      n.timely!==((n.confirmed||n.stamp)<a.entry+'090000'&&p.next.timely&&a.timely&&n.stamp>=n.sourceStamp&&n.stamp>=d.date+'153000'&&n.stamp<a.entry+'090000')||
      !same(n.primary.map(s=>s.code),codes)||n.primary.some((s,i)=>s.close!==a.stocks[i].close)||
      !vec(n.atr,v=>v>0)||!Number.isInteger(c.days)||c.days<0||c.missed<0||c.missed>c.days||
      !Array.isArray(c.history)||c.history.length!==Math.min(c.days,90)||
      c.days&&c.history.at(-1).date!==d.date)return null;
    const high=codes.slice().sort((a,b)=>n.atr[codes.indexOf(a)]-n.atr[codes.indexOf(b)]).slice(-2);
    if(!same(n.high,codes.filter(s=>high.includes(s))))return null;
    const active=n.allow&&n.timely, low=codes.filter(s=>!high.includes(s));
    if(active){
      if(!vec(f.ev,()=>true)||!vec(f.upside,finite)||!vec(f.downside,finite)||
         f.ev.some((v,i)=>Math.abs(v-f.upside[i]+f.downside[i])>1e-8)||
         !['mlp','lstm'].every(k=>vec(f[k],v=>v>=0&&v<=1)))return null;
    }else if(Object.keys(f).length)return null;
    for(const k of keys){
      const v=c.accounts[k];
      if(!v||!finite(v.cash)||!(v.nav>0&&Number.isFinite(v.nav))||!Array.isArray(v.lots)||
          v.lots.length>10||v.exits+v.lots.length!==v.bought||v.wins>v.exits||
          !Number.isFinite(v.dd)||v.dd>0||v.dd< -1||
          c.history.some((r,i)=>!finite(r.accounts[k].nav)||r.date>d.date||i&&r.date<=c.history[i-1].date))return null;
      let plan=[];
      if(active){
        if(k==='base'||k==='trim')plan=codes;
        else if(k==='edge')plan=codes.slice().sort((a,b)=>f.ev[codes.indexOf(b)]-f.ev[codes.indexOf(a)]).slice(0,5);
        else if(Math.max(...f[k])>=n.threshold)plan=low;
      }
      if(!same(n.plans[k],plan))return null;
    }
    return c;
  }
  function practice(d){
    const a=d.latest, codes=a.stocks.map(s=>s.code), high=[codes[1],codes[5]];
    const low=codes.filter(c=>!high.includes(c));
    const ev=[.021,.003,-.004,.017,.009,.002,-.006,.013,.006,.019];
    const forecast={mlp:[.56,.51,.55,.53,.49,.52,.48,.56,.52,.55],
      lstm:[.63,.59,.57,.56,.58,.55,.50,.52,.56,.51],ev,
      upside:ev.map(v=>.034+v),downside:ev.map(()=>.034)};
    const accounts={},plans={};
    for(const k of keys){
      accounts[k]={cash:1e8,nav:1e8,dd:0,lots:[],bought:0,wins:0,exits:0,realized:0,
        gross:0,entryDays:0,eligible:0,gain:0,loss:0,net:0,broken:0};
      plans[k]=!a.allow?[]:k==='mlp'?[]:k==='lstm'?low:k==='edge'?[0,9,3,7,4].map(j=>codes[j]):codes;
    }
    return {start:a.entry,capital:1e8,days:0,missed:0,history:[],accounts,
      next:{date:d.date,entry:a.entry,allow:a.allow,timely:true,stamp:'20261215073000',
        cutoff:'20251230',threshold:.6,high,atr:[.031,.061,.024,.026,.032,.055,.04,.029,.033,.036],
        plans,forecast:a.allow?forecast:{}}};
  }
  function svgNode(tag,attrs){
    const n=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
    return n;
  }
  function curve(series, captions, focus){
    const visible=focus==='base'?keys:['base',focus];
    const values=visible.flatMap(k=>series[k]);
    const min=Math.min(...values,1),max=Math.max(...values,1);
    const width=480, height=178, len=captions.length-1;
    const padding=Math.max(.005,(max-min)*.19);
    const lo=min-padding,hi=max+padding;
    const x=i=>5+407*i/len, y=v=>12+134*(hi-v)/(hi-lo);
    const svg=svgNode('svg',{viewBox:'0 0 '+width+' '+height,role:'img','aria-label':'1억원을 기준으로 한 누적 수익률 곡선'});
    for(const level of [1,lo,hi]){
      const line=y(level);
      svg.append(svgNode('path',{d:'M5 '+line+'H418',stroke:level===1?'#526578':'#293544','stroke-dasharray':'4 4'}));
      const t=svgNode('text',{x:477,y:line+4,'text-anchor':'end'});
      t.textContent=((level-1)*100).toFixed(hi-lo<.1?1:0)+'%';svg.append(t);
    }
    for(const j of new Set([0,Math.round(len/2),len])){
      const t=svgNode('text',{x:x(j),y:171,'text-anchor':j===0?'start':j===len?'end':'middle'});
      t.textContent=captions[j];svg.append(t);
    }
    for(const k of visible){
      const path=svgNode('path',{d:series[k].map((v,i)=>(i?'L':'M')+x(i).toFixed(2)+' '+y(v).toFixed(2)).join(' '),
        fill:'none','stroke-linejoin':'round','stroke-width':k==='base'?2.6:2.2});
      path.dataset.line=k;svg.append(path);
      const dot=svgNode('circle',{cx:x(len),cy:y(series[k][len]),r:3.4});
      dot.dataset.line=k;svg.append(dot);
    }
    const box=el('div','','fc-curve');
    const legend=el('div','','fc-legend');
    const labels=visible.map(k=>{
      const e=el('span',titles[k]+' '+pc(series[k][len]-1));
      e.dataset.line=k;legend.append(e);return e;
    });
    box.append(legend,svg);
    if(len>=2){
      const cursor=svgNode('path',{stroke:'#aebccc','stroke-width':'1.2','stroke-dasharray':'3 4'});
      const dots=visible.map(k=>{
        const dot=svgNode('circle',{r:4,stroke:'#101723','stroke-width':'1.5'});
        dot.dataset.line=k;return dot;
      });
      svg.append(cursor,...dots);
      const input=el('input'), date=el('output');
      input.type='range';input.min='0';input.max=len;input.value=len;input.step='1';
      input.setAttribute('aria-label','누적 수익률 조회 시점');
      function read(){
        const i=Number(input.value);
        cursor.setAttribute('d','M'+x(i)+' 12V146');
        date.textContent=captions[i];
        for(let j=0;j<visible.length;j++){
          const k=visible[j], v=series[k][i];
          labels[j].textContent=titles[k]+' '+pc(v-1);
          dots[j].setAttribute('cx',x(i));dots[j].setAttribute('cy',y(v));
        }
        input.setAttribute('aria-valuetext',date.textContent+' '+labels.map(e=>e.textContent).join(' '));
      }
      input.oninput=read;
      svg.onclick=e=>{
        const bounds=svg.getBoundingClientRect();
        const ratio=Math.min(bounds.width/width,bounds.height/height);
        const px=(e.clientX-bounds.left-bounds.width/2)/ratio+width/2;
        input.value=Math.round((px-5)/407*len);
        read();
      };
      read();
      box.append(add(el('div','','fc-scrub'),date,input));
    }
    return box;
  }
  function selectTable(host,rows,focus,choose,live=false){
    const head=live?['계좌','누적','최대낙폭','보유','청산']:['전략','연복리','최대낙폭','승률','평균 노출'];
    const header=el('div','','fc-grid fc-labels');
    for(const name of head)header.append(el('span',name));
    host.replaceChildren(header);
    for(const k of keys){
      const v=rows[k], e=btn('',()=>choose(k),'fc-grid');
      const shown=live?[pc(v.nav/1e8-1),pc(v.dd),v.lots.length+'개',v.exits+'건']:
        [pct(v.cagr),pct(v.dd),pct(v.win),pct(v.exposure)];
      e.dataset.account=k;
      e.setAttribute('aria-pressed',k===focus);
      const name=label(k);
      const mobile=el('small',(live?'청산 ':'노출 ')+shown[3],'fc-extra');
      e.append(add(el('span','','fc-name'),name,mobile),el('b',shown[0],pos(live?v.nav-1e8:v.cagr)),el('span',shown[1],'fc-neg'),
        el('span',shown[2]),el('span',shown[3]));
      host.append(e);
    }
  }
  function showRanges(w,scenario,span,focus,update,choose){
    const panel=$('fcWindows'),data=window.EngiRanges?.[w];
    if(!panel)return;
    panel.hidden=!data||scenario!=='std';
    if(panel.hidden)return;
    const samples=data[span],base=samples.base,s=samples[focus];
    const title=el('h3','시작한 달에 따라 성과가 달라졌을까?');
    const period=el('select');
    period.setAttribute('aria-label','모의계좌 운용 기간');
    for(const m of [1,3,6,12,24])period.add(new Option(m+'개월씩',String(m)));
    period.value=span;
    period.onchange=()=>update(period.value);
    const top=add(el('div','','fc-range-top'),title,period);
    const first=w==='main'?2022:2019;
    const caption=el('p',first+'년 1월부터 매달 1억원으로 새로 시작해 '+span+'개월 운용한 '+base.count+'개 구간입니다. 2026년 11월까지 온전히 끝난 구간만 사용했습니다.');
    const table=el('div','','fc-range-table');
    const header=el('div','','fc-range-row fc-labels');
    for(const h of ['전략','수익 중앙값','수익 우위','동시 개선'])header.append(el('span',h));
    table.append(header);
    for(const k of keys){
      const item=samples[k], v=item.returns[3];
      const entry=btn('',()=>choose(k),'fc-range-row');
      entry.dataset.account=k;
      entry.setAttribute('aria-pressed',k===focus);
      entry.append(label(k),el('b',pct(v,true),pos(v)),
          el('span',k==='base'?'기준':item.above+'회'),el('span',k==='base'?'기준':item.both+'회'));
      table.append(entry);
    }
    const box=el('div','','fc-range-extra');
    const flags=el('div','','fc-metrics');
    flags.append(tag('수익으로 종료',s.positive+'회'),tag('매수 없음',s.idle+'회'),tag('15% 이상 낙폭',s.dd15+'회'));
    const values=el('div','','fc-metrics');
    values.append(tag('최저 수익률',pct(s.returns[0]),pos(s.returns[0])),
      tag('최고 수익률',pct(s.returns[6]),pos(s.returns[6])),
      tag('최대낙폭 중앙값',pct(s.medianDD),'fc-neg'));
    const what=focus==='base'?'표에서 다른 계좌를 누르면 같은 달에 시작한 B와 비교할 수 있습니다.':
       base.count+'개 구간 중 B보다 낙폭이 작은 구간은 '+s.smallerDD+'개, 수익까지 높은 구간은 '+s.both+'개입니다.';
    box.append(el('h3',titles[focus]+' · '+span+'개월 결과'),flags,values,el('p',what,'fc-callout'));
    const split=add(el('div','','fc-range-split'),table,box);
    panel.replaceChildren(top,caption,split,
      el('p','수익 중앙값은 구간별 누적 수익률의 중앙값입니다. 수익 우위는 B보다 수익률이 높은 구간, 동시 개선은 그중 최대낙폭도 작은 구간입니다. 구간이 겹치므로 횟수를 미래 승률로 해석할 수 없습니다.','fc-note'));
  }

  function initHistory(){
    const data=window.EngiHistory, period=$('fcWindow'), scenario=$('fcScenario');
    if(!data||!data.main){
      $('comparePast').replaceChildren(el('p','과거 검증을 불러오지 못했습니다. 페이지를 새로고침해 주세요.'));
      return;
    }
    for(let y=2026;y>=2019;y--)period.add(new Option(y+'년 한 해',String(y)));
    let focus='trim', span='12';
    function render(){
      const w=period.value,t=scenario.value;
      const rows=data[t==='std'?w:'main_'+t], s=rows[focus], b=rows.base;
      $('fcPeriod').textContent=(dates[w]||w+'년'+(w==='2026'?' 12월 14일까지':''))+' · 각 1억원에서 시작';
      $('fcExplanation').textContent=scenarios[t]+(w!=='main'?' · 체결 가정 변경 시 2022년부터 비교합니다.':'');
      selectTable($('fcResults'),rows,focus,k=>{
        focus=k;render();
        $('fcResults').querySelector('[data-account="'+k+'"]').focus({preventScroll:true});
      });
      const contrast=$('fcContrast');
      contrast.replaceChildren(el('h3',titles[focus]+(s.month?' · 월별 누적 수익률':' · 계좌 성과')));
      if(s.month){
        const series=Object.fromEntries(keys.map(k=>[k,[1,...rows[k].month]]));
        const captions=Array.from({length:s.month.length+1},(_,i)=>i?(
          (w==='main'?2022:2019)+Math.floor((i-1)/12)+'.'+String(1+(i-1)%12).padStart(2,'0')):'시작');
        captions[captions.length-1]='26.12.14';
        contrast.append(curve(series,captions,focus));
      }else{
        contrast.append(row('누적 수익률',pct(s.total,true),pos(s.total)),
          row('기말 평가액',won(1e8*(1+s.total/100))),row('평균 투자 비중',pct(s.exposure)));
      }
      const result=focus==='base'
        ?'기준 계좌입니다. 다른 행을 누르면 B와 차이를 볼 수 있습니다.'
        :'전체 기간 B 대비 연복리 '+diff(s.cagr-b.cagr)+' · 최대낙폭 '+Math.abs(s.dd-b.dd).toFixed(2)+'%p '+(s.dd>=b.dd?'완화':'확대');
      contrast.append(el('p',result,'fc-callout'));
      const box=$('fcInsight');
      const stats=panel(titles[focus]+' · 한 번 거래할 때의 손익');
      const grid=el('div','','fc-metrics');
      grid.append(tag('거래당 평균',pct(s.avg,true),pos(s.avg)),
        tag('평균 이익',pct(s.gain,true),'fc-pos'),tag('평균 손실',s.loss==null?'—':pct(-s.loss),'fc-neg'),
        tag('매수 횟수',num(s.n)+'건'),tag('매수한 날',num(s.entryDays)+'일'),tag('승률',pct(s.win)));
      stats.append(grid);
      if(s.wr20)stats.append(el('p','20거래일씩 묶어 재추출한 개별 95% 구간은 승률 '+s.wr20.map(v=>pct(v)).join(' ~ ')+
        ', 거래당 평균 '+s.ev20.map(v=>pct(v)).join(' ~ ')+'입니다.','fc-note'));
      const rule=panel(titles[focus]+'의 규칙');
      rule.append(el('p',notes[focus]));
      const leader=keys.reduce((a,k)=>rows[k].cagr>rows[a].cagr?k:a);
      const cushion=keys.reduce((a,k)=>rows[k].dd>rows[a].dd?k:a);
      rule.append(row('이 조건에서 연복리 1위',titles[leader]+' '+pct(rows[leader].cagr)),
        row('낙폭이 가장 작은 계좌',titles[cushion]+' '+pct(rows[cushion].dd)),
        el('p','승률이 높아도 진입 기회가 적으면 현금 비중이 커집니다. 같은 날 산 여러 종목은 서로 독립적인 표본으로 보기 어렵습니다.','fc-note'));
      box.replaceChildren(stats,rule);
      const evidence=window.EngiEvidence?.[w];
      if(evidence&&t==='std'){
        const i=keys.indexOf(focus),bound=evidence.paired['3'][focus];
        const limits=detail('B의 상승·하락 구간과 수익률 차이 해석',
          '각 달이 끝난 후 B의 수익률로 나눠 본 월평균 수익입니다. 보합은 제외했습니다. 과거를 설명하는 비교이며 앞으로 오를 달을 알려 주는 신호로 쓸 수 없습니다.');
        for(const [title,n,field] of [['상승',evidence.bWinMonths,'up'],['하락',evidence.bLossMonths,'down']]){
          const values=evidence[field];
          limits.append(row('B '+title+' '+n+'개월', 'B '+pct(values[0],true)+(i?' · '+titles[focus]+' '+pct(values[i],true):'')));
        }
        if(bound){
          limits.append(row('연복리 차이의 동시 95% 구간',diff(bound.low)+' ~ '+diff(bound.high)));
          limits.append(el('p','같은 시기의 결과를 3개월씩 묶어 12,000회 재추출하고 B와 네 계좌의 차이를 함께 보정했습니다. 구간이 0을 포함해 연복리의 우열을 단정하기 어렵습니다. 앞선 전략 탐색 전체를 보정한 값은 아닙니다.'));
        }
        stats.append(limits);
      }
      function onRange(value){
        span=value;
        showRanges(w,t,span,focus,onRange,chooseRange);
        $('fcWindows').querySelector('select')?.focus({preventScroll:true});
      }
      function chooseRange(k){
        const panel=$('fcWindows'), before=panel.getBoundingClientRect().top;
        focus=k;
        render();
        panel.querySelector('[data-account="'+k+'"]').focus({preventScroll:true});
        window.scrollBy(0,panel.getBoundingClientRect().top-before);
      }
      showRanges(w,t,span,focus,onRange,chooseRange);
    }
    period.onchange=()=>{scenario.value='std';render()};
    scenario.onchange=()=>{if(scenario.value!=='std')period.value='main';render()};
    render();
  }
  function paperDetails(c,k){
    const a=c.accounts[k], n=a.exits;
    const stats=panel(titles[k]+' · 계좌 상세');
    const grid=el('div','','fc-metrics');
    grid.append(tag('평가액',won(a.nav)),tag('누적 손익',amount(a.nav-c.capital),pos(a.nav-c.capital)),
      tag('가용 현금',won(a.cash)),tag('청산 승률',n?pct(a.wins/n*100):'—'),
      tag('거래당 평균',n?pc(a.net/n):'—'),tag('평균 노출',pct(a.gross/c.days*100)));
    stats.append(grid,row('실현 손익',amount(a.realized),pos(a.realized)),
      row('평가 손익',amount(a.nav-c.capital-a.realized)),
      row('신호일 · 매수일',a.eligible+'일 · '+a.entryDays+'일'),
      row('평균 이익 · 평균 손실',(a.wins?pc(a.gain/a.wins):'—')+' · '+(n>a.wins?pc(a.loss/(n-a.wins)):'—')));
    if(!n)stats.append(el('p','청산 거래가 쌓이면 승률과 평균 손익을 계산합니다.','fc-note'));
    if(a.broken)stats.append(el('p','가격 단절로 가정한 청산이 '+a.broken+'건 있습니다.','fc-warn'));
    const holdings=panel(titles[k]+' · 모의 보유 '+a.lots.length+'종목');
    if(!a.lots.length)holdings.append(el('p','보유 중인 모의 종목이 없습니다.'));
    for(const lot of a.lots){
      const v=lot.opening*lot.qty*lot.mark/lot.cost-1;
      holdings.append(row(lot.name+' · '+lot.age+'일',lot.broken?'가격 단절':lot.pending?'다음 시가 손절':pc(v),
        lot.broken||lot.pending?'fc-warn':pos(v)));
    }
    const log=panel(titles[k]+' · 최근 모의 체결');
    const reasons={broken:'가격 단절',stop:'손절',target:'익절',time:'만기',gap:'갭 초과',missing:'가격 없음',cash:'현금 부족',held:'보유 중'};
    for(const dayRow of c.history.slice(-15).reverse()){
      const entry=dayRow.accounts[k];
      const status=dayRow.kind==='missed'?'기록 누락':dayRow.kind==='wait'?'시장 관망':
        !entry.plans.length?'모형 관망':'후보 '+entry.plans.length;
      const d=add(el('details'),el('summary',short(dayRow.date)+' · '+status+' · 매수 '+entry.buy.length+' · 청산 '+entry.sell.length));
      d.append(row('기말 평가액',won(entry.nav)),row('현금',won(entry.cash)));
      for(const [,name,open,qty] of entry.buy)d.append(row('매수 · '+name,num(qty)+'주 × '+won(open)));
      for(const t of entry.sell)d.append(row(reasons[t.why]+' · '+t.name,amount(t.pnl)+'  '+pc(t.net),pos(t.net)));
      for(const [code,why] of entry.skip)d.append(row('제외 · '+code,reasons[why]||'조건 미충족'));
      log.append(d);
    }
    return add(el('div','','fc-live-detail'),add(el('div','','fc-split'),stats,holdings),log);
  }
  function live(host,c,selected,choose){
    host.replaceChildren();
    if(!c){host.append(el('p','같은 기준일의 암호화된 비교 기록을 기다리고 있습니다.','fc-banner'));return}
    const caption=day(c.start)+' 시작 · '+c.days+'거래일 경과 · 미기록 '+c.missed+'일';
    host.append(el('p',caption,'fc-banner'));
    if(!c.days){
      const box=panel('첫 종가를 기다리고 있습니다');
      box.append(el('p','각 계좌에 1억원씩 배정했습니다. 첫 거래일 일봉이 확인되면 매수 여부와 평가액이 표시됩니다.','fc-note'));
      for(const k of keys)box.append(row(numbers[k]+'  '+titles[k],'1억원 · 집계 전'));
      host.append(box);
    }else{
      const table=panel('모의계좌 · '+day(c.next.date)+' 종가');
      const result=el('div','','fc-live-rows');
      selectTable(result,c.accounts,selected,choose,true);
      table.append(result,el('p','수익률에 보유 종목의 평가액을 포함합니다. 승률은 청산한 거래만 집계합니다.','fc-note'));
      const chart=panel('누적 수익률 · 최근 '+c.history.length+'거래일');
      const values=Object.fromEntries(keys.map(k=>[k,c.history.map(r=>r.accounts[k].nav/c.capital)]));
      const captions=c.history.map(r=>short(r.date));
      if(c.days<=90){
        captions.unshift('시작');
        for(const k of keys)values[k].unshift(1);
      }
      chart.append(curve(values,captions,selected));
      const delta=(c.accounts[selected].nav-c.accounts.base.nav)/c.capital*100;
      chart.append(el('p',selected==='base'?'기준 계좌와 나머지 네 계좌를 함께 표시합니다.':titles[selected]+'의 누적 수익률은 B 대비 '+diff(delta)+'입니다.','fc-callout'));
      host.append(add(el('div','','fc-split'),table,chart),paperDetails(c,selected));
    }
    host.append(detail('모의계좌 운용 기준','신규 한도는 기본 10%, 최대 10종목입니다. 장전에 저장한 후보만 해당일 시가로 계산하며 공통으로 +15% 전량 익절, 종가 손절 뒤 다음 시가 매도, 20거래일 만기를 적용합니다. 시가가 28% 넘게 상승한 종목은 제외합니다. 편도 수수료 0.015%, 슬리피지 0.05%와 매도세를 가정합니다. 보유 중 가격이 끊기면 마지막 평가액을 유지하다 만기에 30%를 차감합니다. 실제 매매 내역은 반영하지 않습니다.'));
  }
  function dayCard(id,title,wording,muted,extra){
    const card=el('section','','card fc-tile');
    card.dataset.group=id;
    card.append(add(el('h3'),el('small',id),el('span',title)),el('b',wording,muted?'fc-soft':''));
    if(extra)card.append(extra);
    return card;
  }
  function timing(n){
    const wrap=el('div','','fc-gates');
    for(const k of ['mlp','lstm']){
      const v=Math.max(...n.forecast[k]);
      const score=v<.6&&v>=.5995?'<0.600':v.toFixed(3);
      wrap.append(row(titles[k]+' '+score,n.plans[k].length?'통과':'관망',n.plans[k].length?'fc-pass':'fc-warn'));
    }
    return wrap;
  }
  function grid(d,n,open){
    const picks=d.latest.stocks;
    let ordering='base';
    const box=panel('B 후보 10개 · 종목별 비교');
    const switcher=el('div','','fc-tabs fc-order');
    const list=el('div','','fc-candidates');
    const caption=el('p','종목을 누르면 일봉과 수급이 열립니다. 한도는 비중 축소형의 신규 한도입니다.','fc-note');
    const buttons=[['base','B 순위순'],['edge','기대손익순']];
    for(const [k,name] of buttons){
      const b=btn(name,()=>{ordering=k;render()});
      b.dataset.order=k;switcher.append(b);
    }
    function render(){
      for(const b of switcher.children)b.setAttribute('aria-pressed',b.dataset.order===ordering);
      const ranked=picks.map((s,i)=>i).sort((a,b)=>n.forecast.ev[b]-n.forecast.ev[a]);
      const order=ordering==='edge'?ranked:picks.map((s,i)=>i);
      const group=order.map(i=>picks[i]);
      const head=el('div','','fc-candidate fc-labels');
      for(const h of ['B','종목명','한도','AI 진입','예상 손익'])head.append(el('span',h));
      list.replaceChildren(head);
      for(const i of order){
        const s=picks[i], hot=n.high.includes(s.code), f=n.forecast;
        const j=ranked.indexOf(i), models=['mlp','lstm'].filter(k=>n.plans[k].includes(s.code));
        const buy=models.length===2?'둘 다':models.length?titles[models[0]]:hot?'제외':'관망';
        const button=btn('',()=>open(s,group),'fc-candidate');
        const side=add(el('span'),el('b',s.name),el('small','ATR '+pct(n.atr[i]*100)));
        const rank=el('small',j<5?'선별 '+(j+1)+'위':'순위 '+(j+1),j<5?'fc-pass':'');
        button.append(el('span',String(i+1)),side,el('b',hot?'5%':'10%',hot?'fc-warn':''),
          el('span',buy,models.length?'fc-pass':'fc-soft'),add(el('span'),el('b',pc(f.ev[i]),pos(f.ev[i])),rank));
        button.setAttribute('aria-label',s.name+' B '+(i+1)+'위, 비중 한도 '+(hot?'5':'10')+'%, AI '+buy+', 예상 손익 '+pc(f.ev[i])+', 차트 보기');
        list.append(button);
      }
    }
    render();
    const math=detail('기대손익은 어떻게 계산하나요?',
      '예상 수익과 손실에 각각의 발생 가능성을 곱한 뒤 차이를 냅니다. 과거 B 후보가 낸 비용 차감 결과로 학습한 추정치입니다. 값이 음수여도 순위가 5위 안이면 모의 대상에 포함됩니다.');
    const ranked=picks.map((s,i)=>i).sort((a,b)=>n.forecast.ev[b]-n.forecast.ev[a]);
    for(const i of ranked)math.append(row(picks[i].name,pct(100*n.forecast.upside[i])+' − '+
      pct(100*n.forecast.downside[i])+' = '+pc(n.forecast.ev[i])));
    box.append(switcher,caption,list,math);
    return box;
  }
  function today(host,d,c,stale,expired,demo,open){
    host.replaceChildren();
    if(!c||stale||!c.next.timely){
      const message=stale?'최신 종가 확인 필요 · 후보 표시 보류':!c?
        '같은 기준일의 비교 기록 확인 중 · 기존 B 화면은 그대로 사용할 수 있습니다.':'장전 마감 이후 기록 · 이번 신규 진입은 모두 제외합니다.';
      host.append(el('p',message,'fc-banner fc-warn'));
      return;
    }
    const n=c.next, allowed=n.allow, f=n.forecast, plans=n.plans, picks=d.latest.stocks;
    const findName=code=>picks.find(s=>s.code===code).name;
    const meta=demo?'가상 예시':clock(n.confirmed||n.stamp)+' KST 저장';
    const line=short(n.entry)+' 시가 기준 · '+meta+' · '+day(n.cutoff)+'까지 학습';
    host.append(el('p',line,'fc-meta'));
    if(!allowed||expired){
      host.append(el('p',!allowed?'시장 기준 미달로 네 전략 모두 관망합니다. 보유 종목의 청산 기준은 계속 적용합니다.':
        '시가가 지났습니다. 아래는 장전에 저장한 모의 판단입니다.','fc-banner fc-warn'));
    }
    const tiles=el('div','','fc-tiles'), muted=!allowed||expired;
    const passed=['mlp','lstm'].filter(k=>plans[k].length).length;
    tiles.append(dayCard('01','기존 B',allowed?'10개 후보':'관망',muted,el('p','종목당 최대 10%')),
      dayCard('02','비중 축소',allowed?'2개만 5%':'관망',muted,
        el('p',allowed?n.high.map(findName).join(' · '):'변동성 상위 두 종목만 축소')),
      dayCard('03','AI 진입일',allowed?(passed===2?'둘 다 통과':passed?(plans.mlp.length?'MLP':'LSTM')+'만 통과':'둘 다 관망'):'관망',muted||!passed,
        allowed?timing(n):el('p','시장 관망일에는 AI도 쉽니다.')),
      dayCard('04','기대손익',allowed?'5개 선별':'관망',muted,
        el('p',allowed?'1위 '+findName(plans.edge[0])+' · '+pc(f.ev[picks.findIndex(s=>s.code===plans.edge[0])]):'B 후보의 예상 손익 순서')));
    host.append(tiles);
    if(allowed){
      host.append(el('p','최고점이 0.60 이상인 모형은 고변동 두 종목을 제외한 8개를 검토합니다. 0.60은 진입 기준이며 실제 승률과 다릅니다.','fc-note fc-model-note'));
      host.append(grid(d,n,open));
    }
    const how=detail('네 가지 전략을 비교하는 기준','계좌마다 1억원으로 시작합니다. AI 진입일만 두 모형으로 분리해 총 다섯 계좌를 비교합니다. 후보 수는 실제 모의 매수 수와 다를 수 있습니다. 매수 판단은 장 시작 전에 고정하며 지나간 날짜에 소급해 채우지 않습니다.');
    for(const k of keys)how.append(add(el('p'),el('strong',titles[k]+'  '),document.createTextNode(notes[k])));
    host.append(how);
  }
  window.EngiCompare=({open,go})=>{
    let c=null,mode=location.hash==='#research'?'past':location.hash==='#paper'?'paper':'today';
    let account='trim', previous=null, preview=false, stale=false, expired=false;
    const past=$('comparePast'), parent=past.parentElement;
    const publicView=$('publicLab'),button=$('showHistory'),peek=$('comparePeek');
    function tab(value){
      mode=value;
      $('compareToday').hidden=mode!=='today';
      $('comparePaper').hidden=mode!=='paper';
      past.hidden=mode!=='past';
      for(const b of document.querySelectorAll('[data-four]'))b.setAttribute('aria-pressed',b.dataset.four===mode);
    }
    function historyOnly(on){
      past.hidden=!on;
      button.setAttribute('aria-expanded',String(on));
      button.lastElementChild.textContent=on?'검증 접기 ↑':'과거 검증 보기 ↗';
    }
    function address(){
      return mode==='past'?'#research':mode==='paper'?'#paper':'#compare';
    }
    function navigate(value){
      tab(value);go('compare');
    }
    const dashboard=()=>{navigate('today');$('dashboardTabs').scrollIntoView({block:'start'})};
    $('comparePlan').onclick=peek.onclick=dashboard;
    $('compareTab').hidden=false;
    publicView.hidden=false;
    $('publicSlot').append(past);
    button.onclick=()=>{
      historyOnly(past.hidden);
      if(!past.hidden)button.scrollIntoView({block:'start'});
    };
    initHistory();
    historyOnly(mode==='past');
    if(mode==='past')requestAnimationFrame(()=>{if(!publicView.hidden)button.scrollIntoView({block:'start'})});
    for(const b of document.querySelectorAll('[data-four]'))b.onclick=()=>navigate(b.dataset.four);
    function swap(demo){
      preview=demo;
      publicView.hidden=true;
      parent.append(past);
      tab(mode);
    }
    function mark(code){
      if(!c||stale||expired||!c.next.timely||!c.next.allow)return null;
      const n=c.next,hot=n.high.includes(code),rank=n.plans.edge.indexOf(code)+1;
      return {hot,rank,models:['mlp','lstm'].filter(k=>n.plans[k].includes(code)).map(k=>titles[k])};
    }
    function renderLive(){
      live($('comparePaper'),c,account,k=>{
        account=k;renderLive();
        $('comparePaper').querySelector('[data-account="'+k+'"]').focus({preventScroll:true});
      });
    }
    function update(d,p,status){
      if(previous&&previous[0]===d&&previous[1]===p&&stale===status.stale&&expired===status.expired)return false;
      previous=[d,p];stale=status.stale;expired=status.expired;
      c=null;
      try{c=preview?practice(d):p?.comparison?validation(d,p):null}catch(_){c=null}
      const n=c?.next;
      const active=n?.timely&&n?.allow&&!stale&&!expired;
      const text=stale?'자료 확인 필요':!n?'과거 검증 보기':!n.timely?'신규 진입 제외':
        !n.allow?'네 전략 모두 관망':expired?'장전 기록 확인':
        '5% 한도 2개 · AI '+['mlp','lstm'].filter(k=>n.plans[k].length).length+'/2 통과';
      peek.replaceChildren(el('b','모의 비교'),el('span',text),el('span','상세 ›'));
      peek.dataset.active=String(!!active);
      peek.onclick=()=>{navigate(n?'today':'past');$('dashboardTabs').scrollIntoView({block:'start'})};
      today($('compareToday'),d,c,stale,expired,preview,open);
      renderLive();
      return true;
    }
    function marker(code,box){
      const info=mark(code);
      if(!info)return;
      if(info.hot)box.append(el('span','고변동 · 모의 5%','fc-hot'));
      if(info.rank)box.append(el('span','모의 손익 '+info.rank+'위','fc-rank'));
    }
    function plan(code){
      const box=$('comparePlan'),info=mark(code);
      box.hidden=!info;
      if(!info){box.replaceChildren();return false}
      const ai=info.hot?'고변동 제외':info.models.join(' · ')||'관망';
      box.textContent='모의 비교  ·  '+(info.hot?'5% 한도':'10% 한도')+'  ·  AI '+ai+
        '  ·  '+(info.rank?'손익 '+info.rank+'위':'5위 밖')+'  ›';
      return info.hot;
    }
    return {swap,update,marker,plan,address};
  };
})();
