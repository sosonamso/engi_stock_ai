(() => {
  'use strict';
  const $=id=>document.getElementById(id), VERSION='engistock.joint.3', V2='engistock.joint.2', LEGACY='engistock.joint.1', SIZE=262144;
  const ENDPOINT='https://raw.githubusercontent.com/sosonamso/engi_stock_ai/main/joint-latest.json';
  const day=x=>typeof x==='string'&&/^20\d{6}$/.test(x);
  const fmt=x=>Number.isFinite(x)?Math.round(x).toLocaleString('ko-KR'):'—';
  const date=x=>day(x)?x.slice(0,4)+'.'+x.slice(4,6)+'.'+x.slice(6):'—';
  const pct=x=>Number.isFinite(x)?(x>0?'+':'')+x.toFixed(2)+'%':'—';
  const node=(tag,txt='',cls='')=>{const x=document.createElement(tag);x.textContent=txt;x.className=cls;return x};
  const states={waiting:'돌파 대기',triggered:'돌파 체결(모의)',target:'+10% 먼저 도달',stop:'−12% 먼저 도달',expired:'5일 미체결',missing:'시세 단절',timeout:'60일 미도달'};
  let current=null, pending=null, generation=0, context=null, lastAttempt=0, active=null, zoom=80, hover=-1, recentDays=null;
  const rows=$('jointRows'), chart=$('jointChart'), canvas=$('jointCanvas'), ctx=canvas.getContext('2d');
  function metric(name,value){const x=node('div','','jointMetric');x.append(node('small',name),node('b',value));return x}
  function positive(x){return Number.isFinite(x)&&x>0}
  function validate(o,envelope){
    if(![VERSION,V2,LEGACY].includes(o?.version)||o.version!==envelope.version||o.date!==envelope.date||!Number.isInteger(o.scanned)||o.scanned<0||
      !Number.isInteger(o.newCount)||o.newCount<0||!o.benchmark||!['ok','weak','missing'].includes(o.benchmark.state)||
      ![o.benchmark.ret20,o.benchmark.ret60].every(n=>n===null||Number.isFinite(n))||!Array.isArray(o.items)||o.items.length>200)throw Error('joint schema');
    if(o.version!==LEGACY&&(!Array.isArray(o.history)||o.history.length>200||o.historyDays!==(o.version===VERSION?180:60)||
      ![o.historyStart,o.historyEnd].every(d=>d===null||day(d))||
      (o.historyStart===null)!==(o.historyEnd===null)||
      (o.historyStart!==null&&(o.historyStart>o.historyEnd||o.historyEnd>=o.date))||
      o.history.some(s=>!o.historyStart||s.signal<o.historyStart||s.signal>o.historyEnd)))throw Error('joint history');
    const seen=new Set();
    for(const s of [...o.items,...(o.history||[])]){
      if(!/^[A-Z0-9]{6}$/.test(s.code)||typeof s.name!=='string'||!['KOSPI','KOSDAQ'].includes(s.market)||!day(s.signal)||s.signal>o.date||
          !Object.hasOwn(states,s.state)||!Number.isInteger(s.age)||s.age<0||s.age>=(o.version===VERSION?180:131)||
          ![s.signalClose,s.close,s.pivot,s.trigger].every(positive)||s.signalClose>=s.pivot||s.trigger<s.pivot||
          ![s.up,s.down].every(n=>Number.isFinite(n)&&n>=0&&n<=1)||typeof s.risk!=='boolean'||
          ![s.gapPct,s.vol].every(Number.isFinite)||!Array.isArray(s.bars)||!s.bars.length||s.bars.length>350||
          (s.entryDate!==null&&(!day(s.entryDate)||!positive(s.entryPrice)))||
          (s.resultDate!==null&&!day(s.resultDate)))throw Error('joint item');
      if(seen.has(s.code+'-'+s.signal))throw Error('joint duplicate');seen.add(s.code+'-'+s.signal);
      let prev='';
      for(const b of s.bars){
        if(!Array.isArray(b)||b.length!==6||!day(b[0])||b[0]<=prev||b[0]>o.date||
          !b.slice(1).every(positive)||b[2]<Math.max(b[1],b[4])||b[3]>Math.min(b[1],b[4]))throw Error('joint candle');
        prev=b[0];
      }
      if(!s.bars.some(b=>b[0]===s.signal&&b[4]===s.signalClose)||s.bars.at(-1)[4]!==s.close||
          (s.entryDate!==null&&!s.bars.some(b=>b[0]===s.entryDate)))throw Error('joint alignment');
    }
    return o;
  }
  async function open(k,item,c){
    if(![VERSION,V2,LEGACY].includes(item?.version)||item.date!==c.date||item.recipient!==c.recipient||
      typeof item.packet!=='string'||item.packet.length!==350076)throw Error('joint envelope');
    const buf=Uint8Array.from(atob(item.packet),v=>v.charCodeAt(0));
    if(buf.length!==SIZE+412)throw Error('joint size');
    const aes=await crypto.subtle.unwrapKey('raw',buf.slice(0,384),k,{name:'RSA-OAEP'},{name:'AES-GCM'},false,['decrypt']);
    const raw=await crypto.subtle.decrypt({name:'AES-GCM',iv:buf.slice(384,396),additionalData:new TextEncoder().encode('EngiStock/Joint/'+item.version.split('.').at(-1))},aes,buf.slice(396));
    const length=new DataView(raw).getUint32(0);
    if(length<20||length>SIZE-4)throw Error('joint gzip');
    const bytes=new Blob([raw.slice(4,4+length)]).stream().pipeThrough(new DecompressionStream('gzip'));
    return validate(await new Response(bytes).json(),item);
  }
  function render(){
    rows.replaceChildren();$('jointSummary').replaceChildren();
    if(!context)return;
    if(!current){
      $('jointBadge').textContent=pending?'자료 확인 중':'갱신 대기';
      $('jointNote').textContent='기준일 결합형 자료 미확인 · 시장 데이터 또는 집계 오류 가능. 신호 0건으로 해석하지 마세요.';
      return;
    }
    const c=current,b=c.benchmark;
    $('jointBadge').textContent=context.demo?'가상 예시':c.newCount+'건 신규';
    $('jointNote').textContent=(context.demo?'가상 데이터 · ':date(c.date)+' 종가 기준 · ')+
      fmt(c.scanned)+'종목 검사 · '+(context.good?'시세 기준일 일치':'네트워크 확인 필요 · 마지막 검증 자료');
    $('jointSummary').append(metric('신규 신호',c.newCount+'건'),
      metric('시장 필터',b.state==='ok'?'통과':b.state==='weak'?'관망':'미확인'),metric('KODEX 200 · 20일',pct(b.ret20)),
      metric('KODEX 200 · 60일',pct(b.ret60)));
    const historical=c.history||[], combined=[...c.items,...historical];
    const allDays=c.version===VERSION?180:66;
    if(recentDays===null)recentDays=combined.some(s=>s.age<20)?20:combined.some(s=>s.age<60)?60:allDays;
    const filter=node('div','','filters');
    filter.setAttribute('aria-label','신호 발생일 기간 선택');
    for(const n of [5,10,20,60,allDays]){
      const btn=node('button',n===allDays?'전체 복구':n+'거래일');
      btn.setAttribute('aria-pressed',String(recentDays===n));
      btn.onclick=()=>{recentDays=n;render()};filter.append(btn);
    }
    rows.append(filter);
    const live=c.items.filter(s=>s.age<recentDays), history=historical.filter(s=>s.age<recentDays);
    rows.append(node('p',(recentDays===allDays?'전체 복구':'최근 '+recentDays+'거래일')+' · 실제 포착 '+live.length+'건 · 과거 재탐색 '+history.length+'건','jointHint'));
    if(!live.length&&!history.length)rows.append(node('p',b.state==='missing'?'기준일 지수 자료 미확인 · 시그널 판정 불가.':'선택 기간에 조건을 충족한 결합형 신호가 없습니다.','empty'));
    if(live.length){
      rows.append(node('h3','실제 운용 포착 · '+live.length+'건'));
      for(const s of live)renderPick(s,false);
    }
    if(history.length){
      rows.append(node('h3','과거 재탐색 · '+history.length+'건'));
      for(const s of history)renderPick(s,true);
    }
    if(c.historyStart)rows.append(node('p','운영 이전 재검증 '+date(c.historyStart)+' ~ '+date(c.historyEnd)+' 재탐색. 당시까지의 자료로 판정한 가상 신호이며, 재진입 제한은 워밍업부터 모의 적용했습니다. 실제 당시 알림·체결 기록이 아닙니다.','jointHint'));
    else if(c.version===LEGACY)rows.append(node('p','최근 기간 재탐색 자료 갱신 대기 중입니다.','jointHint'));
  }
  function renderPick(s,retro){
      const box=node('article','','mPick jointPick'),head=node('div','','deskHead'),bad=node('b',states[s.state],'jointState');
      bad.dataset.state=s.state;
      head.append(node('strong',s.name),bad);
      const facts=node('div','','jointFacts');
      facts.append(metric(s.bars.at(-1)[0]===current.date?'현재 종가':'추적 종료 종가',fmt(s.close)+'원'),metric('고정 피벗',fmt(s.pivot)+'원'),
        metric('신호일 거리',pct(-s.gapPct)),metric('돌파 기준',fmt(s.trigger)+'원'));
      const score=node('div','','mScores');
      score.append(node('b','급등 '+(100*s.up).toFixed(1)+'점'),node('b','급락 '+(100*s.down).toFixed(1)+'점'+(s.risk?' · 주의':''),s.risk?'alert':''),
        node('small','신호 거래량 '+s.vol.toFixed(2)+'배'));
      const btn=node('button','일봉 · 피벗 · 신호 확인','jointOpen');btn.onclick=()=>showChart(s,retro);
      box.append(head,node('p',s.market+' · '+s.code+' · 신호 '+date(s.signal)+' · '+s.age+'거래일 경과'+(retro?' · 과거 재탐색':s.timely===false?' · 장전 미확정':'')),
        facts,score,btn);rows.append(box);
  }
  function example(dateStr){
    const base=new Date(dateStr.slice(0,4)+'-'+dateStr.slice(4,6)+'-'+dateStr.slice(6)+'T00:00:00Z');
    const ds=[];for(let t=base.getTime();ds.length<271;t-=86400000){const d=new Date(t);if(d.getUTCDay()%6)ds.unshift(d.toISOString().slice(0,10).replaceAll('-',''))}
    const bars=ds.map((d,i)=>{
      const c=Math.round(8300+32*i+580*Math.sin(i/12)+120*Math.sin(i*1.8)),o=Math.round(c*(1+.008*Math.sin(i*2.1)));
      return [d,o,Math.max(o,c)+160,Math.min(o,c)-125,c,65000+Math.round(13000*(1+Math.cos(i*.73)))];
    });
    const ix=bars.length-4,pivot=Math.max(...bars.slice(ix-20,ix).map(b=>b[2]));
    bars[ix][4]=Math.round(pivot*.973);bars[ix][1]=Math.round(pivot*.968);bars[ix][2]=Math.round(pivot*.985);bars[ix][3]=Math.round(pivot*.957);
    bars[ix+1]=[bars[ix+1][0],Math.round(pivot*.978),Math.round(pivot*.995),Math.round(pivot*.97),Math.round(pivot*.99),74000];
    bars[ix+2]=[bars[ix+2][0],Math.round(pivot*.997),Math.round(pivot*1.04),Math.round(pivot*.985),Math.round(pivot*1.027),138000];
    bars[ix+3]=[bars[ix+3][0],Math.round(pivot*1.025),Math.round(pivot*1.085),Math.round(pivot*1.01),Math.round(pivot*1.063),162000];
    return {version:VERSION,date:dateStr,scanned:600,newCount:0,benchmark:{state:'ok',ret20:1.7,ret60:4.8},items:[{code:'X00000',name:'가상테크',market:'KOSDAQ',signal:bars[ix][0],state:'triggered',age:3,close:bars.at(-1)[4],signalClose:bars[ix][4],pivot,trigger:pivot*1.0001,up:.12,down:.27,risk:false,gapPct:100*(1-bars[ix][4]/pivot),vol:1.45,entryDate:bars[ix+2][0],entryPrice:pivot*1.0001,resultDate:null,bars}]};
  }
  async function update(c){
    const changed=!context||context.date!==c.date||context.key!==c.key||context.demo!==c.demo;
    context=c;
    if(changed){recentDays=null;generation++;current=null;pending=null;lastAttempt=0;active=null;if(chart.open)chart.close();render()}
    if(c.demo){if(!current){current=example(c.date);render()}return}
    if(!c.key||!c.recipient)return;
    if(current){$('jointNote').textContent=date(current.date)+' 종가 기준 · '+fmt(current.scanned)+'종목 검사 · '+(c.good?'시세 기준일 일치':'네트워크 확인 필요 · 마지막 검증 자료');return}
    if(pending||Date.now()-lastAttempt<60000)return;
    lastAttempt=Date.now();
    const g=generation;pending=true;render();
    try{
      for(const url of [ENDPOINT+'?t='+Date.now(),'./joint-latest.json']){
        try{
          const res=await fetch(url,{cache:'no-store',credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(9000)});
          if(!res.ok)continue;
          const raw=await res.text();if(raw.length>351000)continue;
          const result=await open(c.key,JSON.parse(raw),c);
          if(g===generation){current=result;break}
        }catch{}
      }
    }finally{if(g===generation){pending=null;render()}}
  }
  function showChart(s,retro=false){
    active=s;zoom=80;hover=-1;
    $('jointChartName').textContent=s.name+' · '+s.code;
    $('jointChartMeta').textContent=(context.demo?'가상 예시 · ':retro?'과거 재탐색 · ':'')+'신호 '+date(s.signal)+' · '+states[s.state]+' · '+date(s.bars.at(-1)[0])+' 차트 기준';
    $('jointChartMetrics').replaceChildren(metric('신호 종가',fmt(s.signalClose)+'원'),metric('피벗',fmt(s.pivot)+'원'),metric('모의 체결',s.entryDate?date(s.entryDate)+' · '+fmt(s.entryPrice)+'원':'미체결'),metric(s.bars.at(-1)[0]===current.date?'현재 종가':'추적 종료 종가',fmt(s.close)+'원'));
    if(!chart.open)chart.showModal();chart.scrollTop=0;draw();
  }
  function draw(){
    if(!active||!chart.open)return;
    const a=active,bars=a.bars,signal=bars.findIndex(b=>b[0]===a.signal);
    const from=Math.max(0,signal-zoom),vis=bars.slice(from),end=vis.length-1;
    const w=canvas.clientWidth,h=canvas.clientHeight,r=Math.min(3,devicePixelRatio||1);if(!w||!h)return;
    canvas.width=Math.round(w*r);canvas.height=Math.round(h*r);ctx.scale(r,r);
    ctx.fillStyle='#fcfdfd';ctx.fillRect(0,0,w,h);ctx.font='10px system-ui,sans-serif';
    const left=12,right=w-(w<420?80:90),top=34,bottom=h-90,volTop=h-75,volBottom=h-24,step=(right-left)/vis.length;
    const x=i=>left+(i+.5)*step;
    const ix=signal-from,entry=vis.findIndex(b=>b[0]===a.entryDate);
    const ma=[20,60,150,200].filter(n=>$('jointMA'+n).getAttribute('aria-pressed')==='true').map(n=>{
      return [n,vis.map((_,i)=>{const j=i+from+1;return j>=n?bars.slice(j-n,j).reduce((s,b)=>s+b[4],0)/n:null})]
    });
    const levels=[{price:a.pivot,color:'#bd7b12',label:'피벗'}];
    if(a.entryPrice)levels.push({price:a.entryPrice*1.1,color:'#13816b',label:'+10%'},{price:a.entryPrice*.88,color:'#c44c58',label:'−12%'});
    const prices=vis.flatMap(b=>[b[2],b[3]]).concat(levels.map(l=>l.price),ma.flatMap(m=>m[1].filter(Number.isFinite)));
    const lo=Math.min(...prices),hi=Math.max(...prices),pad=Math.max((hi-lo)*.08,1),low=lo-pad,high=hi+pad;
    const y=p=>bottom-(p-low)*(bottom-top)/(high-low);
    const line=(x1,y1,x2,y2,col,width=1,dash=[])=>{ctx.strokeStyle=col;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();ctx.setLineDash([])};
    const label=(str,px,py,color='#526477',align='left')=>{ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(str,px,py)};
    ctx.fillStyle='#e8f2f8';ctx.fillRect(x(ix)-step/2,top,right-x(ix)+step/2,volBottom-top);
    for(let i=0;i<5;i++){
      const p=low+(high-low)*i/4;line(left,y(p),right,y(p),'#e4e9ef');label(fmt(p),w-4,y(p)+4,'#667788','right');
    }
    const vmax=Math.max(...vis.map(b=>b[5]),1),bw=Math.max(1,step*.62);
    for(let i=0;i<vis.length;i++){
      const [,o,h,l,c,v]=vis[i],color=c>=o?'#cf4f51':'#3e75ad';
      line(x(i),y(h),x(i),y(l),color,1);ctx.fillStyle=color;ctx.fillRect(x(i)-bw/2,y(Math.max(o,c)),bw,Math.max(1,Math.abs(y(c)-y(o))));
      ctx.globalAlpha=.58;ctx.fillRect(x(i)-bw/2,volBottom,bw,-(volBottom-volTop)*v/vmax);ctx.globalAlpha=1;
    }
    const colors={20:'#18a28b',60:'#6c82c1',150:'#a778ba',200:'#64748b'};
    for(const [n,vals] of ma){for(let i=1;i<vals.length;i++)if(vals[i]!==null&&vals[i-1]!==null)line(x(i-1),y(vals[i-1]),x(i),y(vals[i]),colors[n],1.15)}
    for(const lv of levels){line(left,y(lv.price),right,y(lv.price),lv.color,lv.label==='피벗'?2:1.4,[6,4]);ctx.fillStyle=lv.color;ctx.fillRect(right+2,y(lv.price)-9,w-right-4,18);label(lv.label+' '+fmt(lv.price),w-5,y(lv.price)+4,'#fff','right')}
    line(x(ix),top-3,x(ix),volBottom,'#176a9a',1.8,[4,3]);label('신호 '+a.signal.slice(4,6)+'.'+a.signal.slice(6),Math.max(left+46,Math.min(right-36,x(ix))),18,'#176a9a','center');
    if(entry>=0){ctx.fillStyle='#0f8470';ctx.beginPath();ctx.arc(x(entry),y(a.entryPrice),4,0,Math.PI*2);ctx.fill();line(x(entry),top,x(entry),volBottom,'#13816b',1,[3,3])}
    const result=vis.findIndex(b=>b[0]===a.resultDate);
    if(result>=0&&a.entryPrice&&['target','stop'].includes(a.state)){ctx.beginPath();ctx.arc(x(result),y(a.entryPrice*(a.state==='target'?1.1:.88)),4,0,Math.PI*2);ctx.fillStyle=a.state==='target'?'#13816b':'#c44c58';ctx.fill()}
    line(left,volTop-8,right,volTop-8,'#e0e7ef');label('거래량',left,volTop+3,'#64748b');
    const ticks=[0,Math.round(end/3),Math.round(end*2/3),end];for(const j of new Set(ticks)){const d=vis[j][0];label(d.slice(4,6)+'.'+d.slice(6),x(j),h-6,'#64748b',j===0?'left':j===end?'right':'center')}
    const k=hover>=0?Math.max(0,Math.min(end,hover)):end,b=vis[k];
    if(hover>=0)line(x(k),top,x(k),volBottom,'#546b83',1,[2,3]);
    $('jointQuote').textContent=date(b[0])+'  시 '+fmt(b[1])+' · 고 '+fmt(b[2])+' · 저 '+fmt(b[3])+' · 종 '+fmt(b[4])+' · 거래량 '+fmt(b[5]);
    canvas.dataset.start=from;canvas.dataset.step=step;canvas.dataset.left=left;
    for(const n of [40,80,120])$('jointRange'+n).setAttribute('aria-pressed',String(n===zoom));
  }
  $('jointClose').onclick=()=>chart.close();
  for(const n of [40,80,120])$('jointRange'+n).onclick=()=>{zoom=n;hover=-1;draw()};
  for(const n of [20,60,150,200])$('jointMA'+n).onclick=()=>{const b=$('jointMA'+n);b.setAttribute('aria-pressed',String(b.getAttribute('aria-pressed')!=='true'));draw()};
  canvas.addEventListener('pointermove',e=>{if(!active)return;const x=e.clientX-canvas.getBoundingClientRect().left;hover=Math.floor((x-Number(canvas.dataset.left))/Number(canvas.dataset.step));draw()});
  canvas.addEventListener('pointerleave',()=>{hover=-1;draw()});
  canvas.addEventListener('keydown',e=>{if(!active||!['ArrowLeft','ArrowRight'].includes(e.key))return;e.preventDefault();const max=active.bars.length-Number(canvas.dataset.start)-1;hover=Math.max(0,Math.min(max,(hover<0?max:hover)+(e.key==='ArrowLeft'?-1:1)));draw()});
  new ResizeObserver(draw).observe(canvas);
  window.jointView={update};
})();
