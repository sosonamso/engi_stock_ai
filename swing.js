(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const ROOT = 'sosonamso/engi_stock_ai';
  const FEED = 'swing-latest.json';
  const HOME = 'engi.b.home.v1';
  const note = text => { $('notice').textContent = text; };
  const won = value => Math.round(value).toLocaleString('ko-KR');
  const change = value => (value > 0 ? '+' : '') + (value*100).toFixed(2) + '%';
  const sign = n => n > 0 ? 'up' : n < 0 ? 'down' : '';
  const short = value => value.slice(4,6)+'.'+value.slice(6);
  const label = value => {
    const d = new Date(value.slice(0,4)+'-'+value.slice(4,6)+'-'+value.slice(6)+'T00:00:00Z');
    return short(value)+' ('+'일월화수목금토'[d.getUTCDay()]+')';
  };
  const kst = t => new Date(t + 9*3600000).toISOString();
  const stamp = t => kst(t).slice(0,16).replace(/\D/g, '');
  let packet, key, data, selected, demo=false, busy=false, good=false, trades=[], filter="all", last=0, failed=false;
  const algo = {name:'RSA-OAEP',hash:'SHA-256'};

  // A non-exportable browser key is kept only after a successful trial decryption.
  function localKey(task, value, id=ROOT) {
    return new Promise((resolve,reject) => {
      const req = indexedDB.open('engistock.personal.b',1);
      req.onupgradeneeded = () => req.result.createObjectStore('keys');
      req.onerror = req.onblocked = () => reject(new Error('storage unavailable'));
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('keys', task === 'get' ? 'readonly' : 'readwrite');
        const kv = tx.objectStore('keys');
        let op;
        try {
          op = task === 'set' ? kv.put(value, id) : task === 'remove' ? kv.delete(id) : kv.get(id);
        } catch (err) { db.close(); reject(err); return; }
        tx.oncomplete = () => { db.close(); resolve(op.result); };
        tx.onabort = tx.onerror = () => { db.close(); reject(new Error('storage unavailable')); };
      };
    });
  }
  async function readFeed(forward=false) {
    const file=forward?'forward-latest.json':FEED;
    // GITHUB_TOKEN commits do not trigger a Pages rebuild. Use the live branch.
    const urls = ['https://raw.githubusercontent.com/'+ROOT+'/main/'+file+'?t='+Date.now(),
      'https://api.github.com/repos/'+ROOT+'/contents/'+file+'?ref=main'];
    for (const [idx,url] of urls.entries()) {
      const abort = new AbortController();
      const timeout = setTimeout(()=>abort.abort(),8500);
      try {
        const res = await fetch(url,{cache:'no-store',credentials:'omit',referrerPolicy:'no-referrer',
          signal:abort.signal,headers:idx ? {Accept:'application/vnd.github.raw+json'} : {}});
        if (!res.ok) continue;
        let data = await res.json();
        if (data.encoding==='base64') data=JSON.parse(atob(data.content));
        if(forward){
          if(['engistock.forward.1','engistock.forward.2','engistock.forward.3','engistock.forward.4'].includes(data.version)&&data.date===packet.date&&typeof data.packet==='string'&&data.packet.length<351000)return data;
          continue;
        }
        if (data.version==='engistock.swing.1' && /^20\d{6}$/.test(data.date) && typeof data.packet==='string' &&
            data.packet.length<950000 && (!packet || (data.date>=packet.date && data.version>=packet.version))) return data;
      } catch (_) { /* fall back to the other read-only endpoint */ }
      finally { clearTimeout(timeout); }
    }
    throw Error('download');
  }
  const money=x=>won(x)+'원', pct=x=>(x>0?'+':'')+x.toFixed(2)+'%';
  const text=(id,s)=>$(id).textContent=s;
  const fmt=d=>d.slice(0,4)+'.'+d.slice(4,6)+'.'+d.slice(6);
  const iso=d=>fmt(d).replaceAll('.','-');
  const today=()=>kst(Date.now()).slice(0,10);
  const el=(tag,s='',cls='')=>{const node=document.createElement(tag);node.textContent=s;node.className=cls;return node};
  const action=(s,fn)=>{const btn=el('button',s);btn.onclick=fn;return btn};
  const value=id=>{const x=$(id).value.trim().replaceAll(',','');return /^\d{1,14}$/.test(x)?Number(x):NaN};
  const rank=s=>data.stocks[s.code]?.[1];
  const stats=s=>rank(s)?.[1];
  const score=a=>a?a[0]+'점':'표본 부족';
  const row=(a,b)=>{const r=el('div','','inline');r.append(el('span',a),el('b',b));return r};
  const formatTime=t=>kst(t).slice(11,16);

  async function decrypt(k,item,chart=false,forward=false){
    const buf=Uint8Array.from(atob(item.packet),c=>c.charCodeAt(0));
    if(buf.length!==(forward?262556:chart?5500412:700412))throw Error();
    const aes=await crypto.subtle.unwrapKey('raw',buf.slice(0,384),k,{name:'RSA-OAEP'},{name:'AES-GCM'},false,['decrypt']);
    const raw=await crypto.subtle.decrypt({name:'AES-GCM',iv:buf.slice(384,396),additionalData:new TextEncoder().encode(forward?'EngiStock/Forward/1':chart?'EngiStock/Chart/1':'EngiStock/Swing/1')},aes,buf.slice(396));
    const stream=new Blob([raw.slice(4,4+new DataView(raw).getUint32(0))]).stream().pipeThrough(new DecompressionStream('gzip'));
    const d=await new Response(stream).json(),a=d.latest;
    if(forward){
      if(d.version!==item.version||d.next.date!==item.date||!Array.isArray(d.history))throw Error();
      return d;
    }
    if(chart){
      if(d.date!==item.date||d.days.length!==60||d.days.at(-1)!==d.date)throw Error();
      return d;
    }
    if(d.date!==item.date||a.date!==d.date||a.entry<=a.date||a.allow!==(2*a.above>=a.total)||
       typeof a.timely!=='boolean'||a.stocks.length!==10||d.dates.at(-1)!==d.date||
       a.stocks.some((s,i)=>d.stocks[s.code][1][0]!==i+1||s.close!==d.stocks[s.code][0]))throw Error();
    return d;
  }
  function preview(){
    const names=['가상테크','모의에너지','샘플제약','테스트로봇','연습전기','가상소재','모의산업','샘플반도체','테스트기계','연습정밀'];
    const dates=Array.from({length:22},(_,i)=>new Date(Date.UTC(2026,11,14-i))).filter(t=>t.getUTCDay()%6).map(t=>t.toISOString().slice(0,10).replaceAll('-','')).reverse();
    const stocks={},picks=names.map((name,i)=>{
      const code='X0000'+i,close=[48200,15350,78900,22100,38250,61800,29500,141200,9120,50400][i];
      const avg=[-.51,1.34,2.05,.67,-1.25,.3,1.01,.2,.05,.64][i];
      const a=[Math.round(50+10*avg),avg,42+i,254+i*74,89+i*4,2];
      const stop=Math.min(.12,2*[.031,.061,.024,.026,.032,.055,.04,.029,.033,.036][i]);
      stocks[code]=[close,[i+1,a,stop],[[8,17,5,1,4,10,22,6,9,7][i],[i===1?94:i===4?91:50]],dates.map((_,j)=>Math.round(close*(1-j*.002)))];
      return {name,code,close,market:i%2?'KOSDAQ':'KOSPI',change:[.035,-.021,.019,.048,-.016][i%5],stop,previous:[8,0,5,1,4,10,0,6,9,7][i]};
    });
    return {date:'20261214',dates,stocks,checks:{},latest:{above:390,total:531,entry:'20261215',allow:true,timely:true,stocks:picks},breadth:[41,38,44,49,40,42,58,56,59,51,45,47,49,58,61,59,67,71,75.71,73.45]};
  }
  // Independent daily paper feed. The live B calculator never reads a paper position.
  let paper=null, loadingFor=null;
  const paperRate=n=>change(n/100000000-1);
  function demoPaper(d){
    const a=d.latest;
    const hints={},primary=a.stocks.map((s,i)=>{
      hints[s.code]={rankPrev:[8,17,5,1,4,10,22,6,9,7][i],vol:[2.4,1.9,1.1,.7,.95,1.6,1.2,.9,2,1][i],trend:i%3!==1,pivot:i===0?.02:i===5?.01:-.012*i};
      return {...s,rank:i+1,old:i===1?94:i===4?91:50,score:d.stocks[s.code][1][1][0]};
    });
    return {next:{...a,primary,hints,stamp:'20261215071000',oversold:!a.allow,gate:!a.allow,weak:true,
      oldAbove:a.allow?402:136,oldTotal:531,vGate:a.allow,vcp:a.allow?[{...primary[0],vol:2.4,pivot:.02},{...primary[5],vol:1.6,pivot:.01}]:[],watch:[primary[1],primary[4]],count:2},base:{nav:100000000,dd:0},combo:{nav:100000000,dd:0},
      trio:{nav:100000000,dd:0,lots:[]},vTrades:0,vWins:0,vProfit:0,vStart:a.entry,history:[],start:a.entry,trades:0,profit:0,days:0,missed:0,signals:0};
  }
  async function fetchPaper(){
    const d=data;
    if(!d||demo||(paper?.comparison&&paper?.m)||loadingFor===d)return;
    loadingFor=d;
    try{
      const item=await readFeed(true);
      if(item.date!==d.date||item.recipient!==packet.recipient)throw Error();
      const result=await decrypt(key,item,false,true);
      const a=result.next;
      if(data!==d)return;
      if(a.entry!==d.latest.entry||a.above!==d.latest.above||a.total!==d.latest.total||
        a.allow!==d.latest.allow||a.oversold!==(5*a.above<a.total)||
        a.gate!==(!a.allow&&a.above*a.oldTotal<=a.oldAbove*a.total)||
        a.primary.length!==10||a.primary.some((s,i)=>s.code!==d.latest.stocks[i].code||s.close!==d.latest.stocks[i].close)||
        a.watch.some(s=>s.old<90||d.stocks[s.code]?.[1]?.[0]!==s.rank))throw Error();
      if(result.trio&&(!Array.isArray(a.vcp)||!Array.isArray(result.trio.lots)||
        a.vGate!==(10*a.above>=7*a.total&&a.above*a.oldTotal<=a.oldAbove*a.total)||
        a.vcp.some(s=>s.vol<1.5||s.pivot<0||d.stocks[s.code]?.[1]?.[0]!==s.rank||d.stocks[s.code][0]!==s.close)))throw Error();
      if(result.m&&!mValid(result.m,d)){delete result.m;result.mInvalid=true}
      paper=result;
    }catch{
      if(data===d)text('paperState','기준일이 일치하는 모의 기록 대기 · 자동 재확인');
    }finally{
      if(loadingFor===d)loadingFor=null;
    }
    if(data===d&&paper){renderLedger();list();status()}
  }
  // M is a separate frozen next-open list. This view never places an order.
  function mDemo(d){
    const empty={nav:100000000,cash:100000000,dd:0,bought:0,exits:0,wins:0,gain:0,loss:0,targets:0,realized:0,broken:0,lots:[]};
    const items=d.latest.stocks.slice(0,2).map((s,i)=>({...s,up:[.112,.097][i],down:[.27,.36][i],risk:!!i,
      volume:i?1.2:1.7,pivot:Math.round(s.close*(i?1.02:1.01)),cupDays:i?127:93,handleDays:i?8:11}));
    return {version:'engistock.mforward.1',capital:100000000,start:d.latest.entry,days:0,missed:0,account:empty,base:empty,history:[],
      next:{model:'M-2026.1',date:d.date,entry:d.latest.entry,stamp:d.latest.entry+'071000',confirmed:d.latest.entry+'071100',
        benchmark:'ok',patterns:4,scanned:530,qualified:2,items,timely:true,upCut:.0827,downCut:.3231}};
  }
  function mValid(j,d){
    try{
      const a=j.next;
      return j.version==='engistock.mforward.1'&&j.capital===100000000&&Array.isArray(j.history)&&
        [j.account,j.base].every(x=>x.nav>=0&&x.cash>=0&&Array.isArray(x.lots))&&
        a.date===d.date&&a.entry===d.latest.entry&&a.model==='M-2026.1'&&typeof a.timely==='boolean'&&
        /^20\d{12}$/.test(a.confirmed)&&/^20\d{12}$/.test(a.stamp)&&
        (!a.timely||(d.latest.timely&&a.stamp>=d.date+'153000'&&a.confirmed>=d.date+'153000'&&
          a.stamp<a.entry+'090000'&&a.confirmed<a.entry+'090000'))&&
        ['ok','weak','missing'].includes(a.benchmark)&&a.scanned>0&&a.scanned>=a.patterns&&a.patterns>=a.qualified&&
        (a.benchmark!=='weak'||a.qualified===0)&&Array.isArray(a.items)&&a.items.length===Math.min(10,a.qualified)&&
        new Set(a.items.map(s=>s.code)).size===a.items.length&&a.items.every(s=>
          /^[A-Z0-9]{6}$/.test(s.code)&&typeof s.name==='string'&&s.close>0&&s.close===d.stocks[s.code]?.[0]&&
          Number.isFinite(s.up)&&s.up>=a.upCut&&s.up<=1&&Number.isFinite(s.down)&&s.down>=0&&s.down<=1&&
          (s.down>=a.downCut)===s.risk&&s.pivot>0&&Number.isFinite(s.volume));
    }catch{return false}
  }
  const mLabel=n=>n==null?'—':(100*n).toFixed(1)+'점';
  const cashRate=(n,capital)=>change(n/capital-1);
  function mReport(j){
    const report=$('mReport'),log=$('mLog');
    report.replaceChildren();log.replaceChildren();
    if(!j){report.append(el('p','기준일이 일치하는 장전 모의계좌를 기다리고 있습니다.'));return}
    const a=j.account,b=j.base;
    report.append(el('p',fmt(j.start)+' 시작 기준 · '+j.days+'거래일 경과 · 장전 확정 누락 '+j.missed+'일 · 각 1억원'));
    const table=el('table');
    const tr=(key,base,m,heading=false)=>{
      const line=el('tr'),tag=heading?'th':'td';
      line.append(el('th',key),el(tag,base),el(tag,m));table.append(line);
    };
    tr('같은 기간','B','M',true);
    const win=x=>x.exits?(100*x.wins/x.exits).toFixed(1)+'%':'—';
    const payoff=x=>x.loss<0&&x.wins&&x.exits>x.wins?(-x.gain/x.wins*(x.exits-x.wins)/x.loss).toFixed(2):'—';
    for(const [label,value] of [['평가액',x=>money(x.nav)],['수익률',x=>cashRate(x.nav,j.capital)],['최대 낙폭',x=>change(x.dd)],
      ['매수 / 완료',x=>x.bought+' / '+x.exits],['승률',win],['평균 손익비',payoff],['실현손익',x=>money(x.realized)],['현재 보유',x=>x.lots.length+'종목']]){
      tr(label,value(b),value(a));
    }
    report.append(table,el('p','M 목표 도달 '+a.targets+'건 · 시세 단절 정산 B '+b.broken+'건 / M '+a.broken+'건 · 완료 거래 기준 승률과 손익비'));
    const why={target:'목표 익절',early:'3·5일 조기 청산',stop:'종가 손절',time:'20일 만기',sma60:'60일선 이탈',broken:'시세 단절 정산'};
    for(const t of a.lots){
      const stage=t.broken?'가격 기준 확인':t.pending?(why[t.pending]||'청산')+' 대기':t.touch?'잔량 60일선 추적':'목표 전';
      log.append(el('p','M 모의 보유 · '+t.name+' · '+t.age+'일째 · '+won(t.qty)+'주 · '+stage));
    }
    const days=el('details');days.append(el('summary','최근 45거래일 M 모의 체결 보기'));
    const skips={gap:'시가 갭 제외',cash:'현금 부족',missing:'시세 확인 필요',full:'보유 한도',held:'기보유'};
    let count=0;
    for(const e of [...j.history].reverse()){
      const messages=[...e.buy.map(t=>t[1]+' 매수 '+won(t[3])+'주 · '+money(t[2])),
        ...e.sell.map(t=>t.name+' '+why[t.why]+' '+won(t.qty)+'주 · '+money(t.pnl)),
        ...e.skip.map(t=>t[0]+' '+(skips[t[1]]||'제외'))];
      if(messages.length){days.append(el('p',fmt(e.date)+' · '+messages.join(' / ')));count++}
    }
    if(!count)days.append(el('p','기록된 모의 체결이 없습니다.'));
    log.append(days);
  }
  // Read-only reference. No chart, holding or private key leaves this browser.
  let review=null, reviewPending=null, reviewChecked=0;
  const reviewVersion='engistock.review.1';
  const reviewRate=(n,d)=>(100*n/d).toFixed(1)+'%';
  function readStats(item,d){
    const vector=(v,n,max=1000000)=>Array.isArray(v)&&v.length===n&&
      v.every(x=>Number.isSafeInteger(x)&&x>=0&&x<=max);
    if(d?.version!==reviewVersion||d.version!==item.version||d.date!==item.date||d.edition!==item.edition||
       !Array.isArray(d.cup)||d.cup.length!==3||!d.cup.every(v=>vector(v,4)&&v[0]>=20&&v[0]>=v[1]&&v[1]>=v[2]&&v[2]>=v[3]&&v[2]>0)||
       !Array.isArray(d.touch)||d.touch.length!==3||!d.touch.every(v=>vector(v,5)&&v[0]>=20&&v[0]===v[1]+v[2]+v[3]&&v[4]<=v[2])||
       d.touch[0].some((n,i)=>n!==d.touch[1][i]+d.touch[2][i])||
       !vector(d.pair,4)||!d.pair[0]||d.pair[2]>d.pair[1]||d.pair[1]>d.pair[3]||d.pair[3]>10000)throw Error();
    return d;
  }
  async function openStats(k,item,who,asOf){
    if(!item||item.version!==reviewVersion||item.recipient!==who||!/^20\d{6}$/.test(item.date)||
       item.date>asOf||!/^20\d{8}$/.test(item.edition)||item.edition.slice(0,8)<item.date||
       typeof item.packet!=='string'||item.packet.length!==6012)throw Error();
    const bytes=Uint8Array.from(atob(item.packet),c=>c.charCodeAt(0));
    if(bytes.length!==4508)throw Error();
    const aes=await crypto.subtle.unwrapKey('raw',bytes.slice(0,384),k,{name:'RSA-OAEP'},{name:'AES-GCM'},false,['decrypt']);
    const raw=await crypto.subtle.decrypt({name:'AES-GCM',iv:bytes.slice(384,396),
      additionalData:new TextEncoder().encode('EngiStock/Review/1')},aes,bytes.slice(396));
    const len=new DataView(raw).getUint32(0);
    if(raw.byteLength!==4096||len>4092||len<20)throw Error();
    return readStats(item, JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(raw.slice(4,4+len))));
  }
  function reviewBlock(title){
    const node=el('details','','studyRef');
    node.append(el('summary',title));return node;
  }
  function showStats(){
    const root=$('reviewHub');
    root.hidden=true;root.replaceChildren();
    if(!review||demo)return;
    const box=reviewBlock('돌파 연구 결과  ·  '+fmt(review.date)+'까지');
    const [n,f,tr,hit]=review.cup[0], [p,match,lo,hi]=review.pair;
    const title=(s)=>box.append(el('strong',s));
    title('컵앤핸들  ·  M60 피벗 돌파 모의 거래');
    box.append(row('5거래일 내 돌파',won(f)+' / '+won(n)+'건'),
      row('매도 전 +30% 도달',won(hit)+' / '+won(tr)+'건'),
      el('p','돌파 주문을 가정하고 중복 체결을 제외했습니다. 기존 시가 진입 모의계좌와 조건이 다릅니다.'));
    title('별도 연구 M  ·  20일 고점 기준');
    box.append(el('p','변동폭과 피벗 거리가 비슷한 성공·실패 '+won(p)+'쌍에서 봉 모델이 성공 쪽을 높게 평가한 비율은 '+
      reviewRate(match,10000)+'입니다. 95% 구간 '+reviewRate(lo,10000)+'~'+reviewRate(hi,10000)+'로 우위가 불확실합니다.'));
    title('장중 처음 +10%에 닿은 날의 종가');
    for(const i of [1,2]){
      const [count,up,back]=review.touch[i];
      box.append(row(i===1?'종가 +10% 이상':'종가 0% 초과~+10% 미만',reviewRate(up,count)),
        el('p',won(count)+'건 중 +30% 먼저 '+won(up)+'건 · 매수가 먼저 '+won(back)+'건'));
    }
    box.append(el('p','다음 날부터 매수 후 60거래일까지 비교했습니다. 어느 쪽에도 닿지 않은 거래도 분모에 포함합니다.'),
      el('small','2022년 이후 과거 표본 · 실시간 예측이나 추가 매도 신호로 사용하지 않습니다.'));
    root.append(box);root.hidden=false;
  }
  async function fetchStats(){
    const d=data,k=key,who=packet?.recipient;
    if(!d||!k||!who||demo||reviewPending===d||Date.now()-reviewChecked<300000)return;
    reviewPending=d;
    try{
      let result;
      for(const url of ['https://raw.githubusercontent.com/'+ROOT+'/main/review-latest.json?t='+Date.now(),'./review-latest.json']){
        try{
          const res=await fetch(url,{credentials:'omit',cache:'no-store',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(9000)});
          if(!res.ok)continue;
          const raw=await res.text();if(raw.length>6600)continue;
          result=await openStats(k,JSON.parse(raw),who,d.date);
          break;
        }catch{}
      }
      if(d!==data||k!==key||demo||who!==packet?.recipient)return;
      reviewChecked=Date.now();
      if(!result||review&&result.edition<=review.edition)return;
      review=result;
      showStats();mDisplayKey='';status();book();
    }catch{}finally{if(reviewPending===d)reviewPending=null}
  }
  function candidateReference(s){
    const gap=(s.pivot-s.close)*100;
    const i=gap>0&&gap<=s.pivot?1:gap>s.pivot&&gap<=3*s.pivot?2:0;
    if(!i)return el('p','해당 피벗 거리의 비교 표본 부족','studyEmpty');
    const [n,b,tr,h]=review.cup[i];
    const box=reviewBlock('유사 거리의 컵 돌파 기록  ·  '+n+'건');
    box.append(el('p','종가가 피벗보다 '+(i===1?'0% 초과~1% 이하':'1% 초과~3% 이하')+' 낮았던 신호'),
      row('5일 내 돌파',b+' / '+n+'건'),row('매도 전 +30%',h+' / '+tr+'건'),
      el('p','중복 체결 제외 · 돌파 주문 가정 · 표본이 작아 참고용입니다.'));
    return box;
  }
  function holdingReference(t,bars){
    const start=bars.findIndex(b=>b[0]===X.ymd(t.bought));
    if(start<0)return null;
    const history=bars.slice(start,start+61);
    const first=history.findIndex(b=>b[1]*10>=t.cost*11);
    if(first<0||first>=60)return null;
    const [date,high,,cl]=history[first];
    if(first===0&&!t.atOpen&&cl*10<t.cost*11)return el('p','매수일 +10% 고가의 체결 전후 순서가 불분명해 비교를 생략합니다.','studyEmpty');
    if(high*10>=t.cost*13||cl<=t.cost||history.slice(0,first+1).some(b=>b[2]*100<=88*t.cost))return null;
    const v=review.touch[cl*10>=11*t.cost?1:2];
    const box=reviewBlock('첫 +10% 도달  ·  '+short(date)+' 종가 '+change(cl/t.cost-1));
    box.append(el('p','같은 종가 구간의 연구용 M 사례 '+won(v[0])+'건'),
      row('매수가 복귀 전 +30%',won(v[1])+'건 · '+reviewRate(v[1],v[0])),
      row('매수가 먼저 복귀',won(v[2])+'건 · '+reviewRate(v[2],v[0])),
      el('p','다음 날부터 매수 후 60거래일까지 · M60과 다른 과거 표본입니다. 매도 기준은 유지됩니다.'));
    return box;
  }
  let mDisplayKey='';
  function showM(stale,expired){
    const j=paper?.m,a=j?.next,d=data.latest;
    const stateKey=JSON.stringify([data.date,d.entry,paper?.version,!!j,!!paper?.mInvalid,a?.confirmed,a?.items,stale,expired,good,demo,trades.map(t=>[t.code,!!t.sale])]);
    if(mDisplayKey===stateKey)return;
    mDisplayKey=stateKey;
    const rows=$('mRows');rows.replaceChildren();mReport(j);
    const info=(tone,title,msg)=>{$('mDesk').dataset.tone=tone;text('mBadge',title);text('mNote',msg)};
    if(stale)return info('warn','판정 보류','최신 시세와 장전 기록을 확인하고 있습니다. 이전 후보는 표시하지 않습니다.');
    if(!a)return info('warn',paper?.mInvalid?'시세 대조 필요':'자료 대기',paper?.mInvalid?'M 기록과 기준 시세가 일치하지 않습니다.':'M 후보를 확인할 수 없습니다. 갱신 후 자동으로 다시 확인합니다.');
    const note=fmt(a.date)+' 종가 · '+short(a.entry)+' 시가 기준 · '+won(a.scanned)+'종목 검사 · 컵 '+a.patterns+'건 · 통과 '+a.qualified+'건';
    if(!a.timely)return info('warn','시한 경과',note+' · 개장 전 미확정으로 신규 진입에서 제외했습니다.');
    if(a.benchmark==='weak')return info('wait','시장 하락 필터',note+' · 시장 기준에 따라 쉽니다.');
    const missing=a.benchmark==='missing';
    info(missing?'warn':expired||!a.items.length?'wait':'ready',expired?'지난 후보':missing?'시장 필터 미확인':a.items.length?'후보 '+a.items.length+'건':'충족 0건',
      note+(a.qualified>10?' · 상위 10개 표시':'')+(missing?' · 지수 자료 누락으로 관찰·모의 전용':'')+(expired?' · 시가 지남':'')+
      ' · '+a.model+' · '+short(a.confirmed.slice(0,8))+' '+a.confirmed.slice(8,10)+':'+a.confirmed.slice(10,12)+' 확정');
    for(const [i,s] of a.items.entries()){
      const box=el('article','','mPick'),hdr=el('div','','deskHead');
      const held=trades.some(t=>!t.sale&&t.code===s.code);
      hdr.append(el('strong',(i+1)+'. '+s.name),el('b',money(s.close)));
      const scores=el('div','','mScores');
      scores.append(el('b','급등 '+mLabel(s.up)),el('b','급락 '+mLabel(s.down)+(s.risk?' · 주의':''),s.risk?'alert':''),el('small','거래량 '+s.volume.toFixed(2)+'배'));
      const controls=el('div','','mActions');
      const chart=action('패턴·일봉·수급 보기',()=>openChart(s,null,'M'));chart.className='mChart';
      const register=action(held?'보유 내역 확인':'매수 체결 기록',()=>{
        if(held){showTab('book');$('bookView').scrollIntoView({block:'start'});return}
        edit(null,false,{...s,fromM:true,stop:.10,signalDay:a.date,entryDay:a.entry});
      });register.className='mRegister';controls.append(chart,register);
      box.append(hdr,el('p',s.market+' · '+s.code+(held?' · 보유 중':'')+' · 컵 '+s.cupDays+'일 · 핸들 '+s.handleDays+'일'),
        scores,el('p','피벗 '+money(s.pivot)+' · 피벗 대비 '+change(s.close/s.pivot-1)),controls);
      if(review&&!demo){box.insertBefore(candidateReference(s),controls)}
      rows.append(box);
    }
    if(a.items.length)rows.append(el('p','점수는 실제 확률이 아닙니다. 시가가 전일 종가 대비 −28% 이하 또는 +28% 초과면 모의 진입에서 제외합니다.','mHint'));
  }
  $('mCompareLink').onclick=()=>{showTab('picks');$('mPaper').open=true;$('mPaper').scrollIntoView({block:'start'})};
  $('mRules').onclick=()=>{$('methods').showModal();$('methods').scrollTop=0};

  function renderLedger(){
    const a=paper.next;
    const box=$('paperPicks');box.replaceChildren();
    if(a.gate&&a.timely){
      a.watch.forEach((s,i)=>{
        const btn=action('',()=>openChart(s,null,true));
        btn.append(el('small',i<2?'우선 검토 '+(i+1):'예비 '+(i-1)),el('b',s.name),el('span','B '+s.rank+'위'),
          el('small','전일 '+s.old+'점 → '+(s.score==null?'표본 부족':s.score+'점')+'  ↗'));
        box.append(btn);
      });
    }
    const vb=$('vPicks');vb.replaceChildren();
    for(const [i,s] of (a.vcp||[]).entries()){
      const btn=action('',()=>openChart(s,null,'vcp'));
      btn.append(el('small',!a.vGate?'조건 미달 · 관찰':i<2?'모의 우선 '+(i+1):'예비 '+(i-1)),
        el('b',s.name),el('span','B '+s.rank+'위'),el('small','거래량 '+s.vol.toFixed(1)+'배 · 전고점 +'+(100*s.pivot).toFixed(1)+'% ↗'));
      vb.append(btn);
    }
    const ledger=$('paperLog');ledger.replaceChildren();
    const p=paper;
    const stats=el('div','','paperStats');
    for(const [k,v] of [
      ['기존 B',paperRate(p.base.nav)],['B + 반등',paperRate(p.combo.nav)],
      ['세 전략 통합',p.trio?paperRate(p.trio.nav):'대기'],
      ['반등 − B',((p.combo.nav-p.base.nav)/1e6).toFixed(2)+'%p'],
      ['통합 − 반등',p.trio?((p.trio.nav-p.combo.nav)/1e6).toFixed(2)+'%p':'—'],
      ['통합 최대낙폭',p.trio?change(p.trio.dd):'—'],
      ['VCP 청산',p.trio?p.vTrades+'건':'—'],['VCP 승률',p.vTrades?(100*p.vWins/p.vTrades).toFixed(1)+'%':'—'],
      ['VCP 실현손익',p.trio?money(p.vProfit):'—'],
      ['반등 청산',p.trades+'건'],['반등 승률',p.trades?(100*p.wins/p.trades).toFixed(1)+'%':'—'],
      ['반등 실현손익',money(p.profit)]]){
      const chip=el('div');chip.append(el('small',k),el('strong',v));stats.append(chip);
    }
    ledger.append(stats,el('p',fmt(p.start)+'부터 · 모의 계좌별 1억 원 · '+p.days+'일 처리 · 장전 누락 '+p.missed+'일'),
      el('p','최대낙폭  B '+change(p.base.dd)+' / 병행 '+change(p.combo.dd)+' · 반등 평균 '+(p.trades?change(p.totalReturn/p.trades):'—')),
      el('p','20일선 위 비율이 50% 미만이고 전일보다 늘지 않으면 전일 90점 이상인 오늘 적격 종목을 B 순위로 최대 10개 저장합니다. 보유·시세 단절·28% 초과 갭 등을 제외하고 현금과 빈자리 범위에서 최대 두 종목을 시가 매수, 당일 종가 청산합니다. 매도 불가 시 이월합니다.'),
      el('p','총 10종목 · 종목당 최대 10% · 편도 수수료 0.015% 및 체결 비용 0.05%와 매도세 반영. 반등은 연구용이며 실계좌나 내 매매와 연결되지 않습니다.'));
    if(p.trio){
      ledger.append(el('p',fmt(p.vStart)+'부터 통합 모의계좌에 VCP를 우선 배정합니다. 20일선 위 종목 비율이 70% 이상이고 전날보다 늘지 않은 날만 최대 2종목을 다음 시가에 매수해 5거래일째 종가에 청산합니다. 매도 불가 시 이월합니다.'),
        el('p','VCP는 장기 정배열·상대강도 상위권·변동 폭과 거래량 감소 후 5거래일 안에 20일 전고점에 도달하고 거래량이 직전 20일 평균의 1.5배 이상인 종목입니다. B 순으로 최대 10개 표시합니다. 아직 검증 중인 조건입니다.'));
      for(const l of p.trio.lots.filter(l=>l.vcp))ledger.append(el('p','VCP 모의 보유 · '+l.name+' · '+short(l.date)+' 진입 · '+l.age+'일째 · '+won(l.qty)+'주'+(l.broken?' · 시세 단절':'')));
    }
    if(!p.history.length)ledger.append(el('p','첫 장전 기록 이후 종가 자료가 들어오면 결과가 표시됩니다.'));
    for(const day of p.history.slice().reverse()){
      const entry=el('details');
      const kind={late:'장전 누락 · 신규 제외',signal:'반등 신호',base:'기존 B 검토',wait:'관망'}[day.kind];
      entry.append(el('summary',fmt(day.date)+' · '+kind+' · 반등 청산 '+day.results.length+'건'+(day.vNames?.length||day.vResults?.length?' · VCP':'')));
      if(day.stamp)entry.append(el('p','기록 '+fmt(day.stamp.slice(0,8))+' '+day.stamp.slice(8,10)+':'+day.stamp.slice(10,12)+' KST'));
      if(day.candidates.length)entry.append(el('p','후보  '+day.candidates.join(' · ')));
      for(const r of day.results)entry.append(el('p',r.name+' · '+short(r.buy)+' '+won(r.qty)+'주 · '+money(r.opening)+' → '+(r.close?money(r.close):'단절 감액')+' · '+money(r.pnl)+' ('+change(r.net)+')'));
      for(const [name,why] of day.events)entry.append(el('p',name+' · '+({gap:'갭 초과',held:'기보유',cash:'현금 부족',missing:'시세 확인 불가'})[why]));
      if(day.vNames?.length)entry.append(el('p','VCP 후보  '+day.vNames.join(' · ')));
      if(day.vBought?.length)entry.append(el('p','VCP 모의 진입  '+day.vBought.join(' · ')));
      for(const r of day.vResults||[])entry.append(el('p','VCP 청산 · '+r.name+' · '+short(r.buy)+' '+won(r.qty)+'주 · '+money(r.opening)+' → '+(r.close?money(r.close):'단절 감액')+' · '+money(r.pnl)+' ('+change(r.net)+')'));
      for(const [name,why] of day.vSkipped||[])entry.append(el('p','VCP '+name+' · '+({gap:'갭 초과',held:'기보유',cash:'현금 부족',missing:'시세 확인 불가'})[why]));
      entry.append(el('p','B '+money(day.base)+' / 반등 병행 '+money(day.combo)+(day.trio?' / 통합 '+money(day.trio):'')));
      ledger.append(entry);
    }
    text('paperToggle',p.trio?'모의 성과 비교 · B / B+반등 / 통합 '+(p.days?paperRate(p.trio.nav):'집계 대기'):'모의 성과 · 반등 '+p.trades+'건 청산');
  }
  function paperStatus(stale,expired){
    const a=data.latest,oversold=a.above*5<a.total;
    $('pulse').dataset.alert=stale?'off':oversold?'on':'normal';
    text('alertName',(stale?'지난 기준 · ':'')+(oversold?'시장 과매도 경보':'과매도 아님'));
    const n=paper?.next;
    const diff=n?(100*(n.above/n.total-n.oldAbove/n.oldTotal)):null;
    text('alertDesc','20일선 위 '+(100*a.above/a.total).toFixed(1)+'% · 경보 < 20%'+(n?' · 전일 대비 '+(diff>0?'+':'')+diff.toFixed(2)+'%p':''));
    $('vPanel').hidden=!n;
    $('vPicks').hidden=stale||!n?.timely;
    const ready=paper?.trio;
    text('vBadge',stale?'지난 자료':!ready?'첫 기록 대기':!n.timely?'장전 미확정':!n.vGate?'관찰만':!n.vcp.length?'패턴 없음':(expired?'기록 ':'후보 ')+n.vcp.length+'개');
    $('vPanel').dataset.active=ready&&!stale&&!expired&&n.timely&&n.vGate&&n.vcp.length?'yes':'no';
    text('vState',!ready?'다음 신규 장전 기록부터 통합 모의계좌를 추적합니다.':stale?'자료 갱신 대기':!n.timely?'시한 경과 · 모의 진입 제외':!n.vGate?(10*n.above<7*n.total?'시장폭 70% 미만':'시장폭 상승')+' · 신규 VCP 진입 없음':'시장폭 70% 이상 · 하락 또는 보합 · 5일 보유'+(expired?' · 시가 지남':''));
    $('paperDetails').hidden=!n;
    $('paperPicks').hidden=!n||stale;
    if(!n)return;
    const valid=n.gate&&n.timely&&n.count>0;
    const badge=stale?'자료 확인 필요':!n.timely?'장전 미확정':n.allow?'B 조건 충족 · 반등 대기':!n.weak?'시장 비율 상승 · 대기':!n.count?'조건 일치 없음':(expired?'기록 ':'후보 ')+n.count+'개';
    text('paperBadge',badge);
    text('paperState',label(n.entry)+' 기준 · '+(demo?'가상 예시':!n.timely?'장전 시한 경과 · 모의 진입 제외':short(n.stamp.slice(0,8))+' '+n.stamp.slice(8,10)+':'+n.stamp.slice(10,12)+' 저장')+
      (valid&&!stale?' · '+(expired?'종가 집계 대기':'시가 → 종가')+' · 최대 2종목'+(n.count>10?' · 상위 10개 표시':''):''));
  }
  function focusInfo(s,i){
    const a=paper?.next.hints[s.code],info=[],risk=[];
    const prev=a?.rankPrev??data.stocks[s.code]?.[2]?.[0];
    if(paper?.next.vcp?.some(v=>v.code===s.code))info.push('VCP 관찰');
    if(a?.pivot>=0)info.push('20일 전고점 도달');
    if(a?.vol>=1.5)info.push('거래량 '+a.vol.toFixed(1)+'배');
    if(prev&&prev>i+3)info.push('순위 ↑'+(prev-i-1));
    if(!s.previous&&!(prev>i+3))info.push('TOP 10 신규');
    if(a&&!a.trend)risk.push('20일선 이하');
    if(s.stop>=.1)risk.push('손절 폭 '+(100*s.stop).toFixed(1)+'%');
    if(s.change>=.10)risk.push('급등 주의');
    if(!stats(s))risk.push('표본 부족');
    if(trades.some(t=>!t.sale&&t.code===s.code))risk.push('보유 중');
    const focus=!!a&&(a.pivot>=0||(a.vol>=1.5&&(!s.previous||prev>i+3)));
    if(a&&!info.length)info.push(a.trend?'20일선 위':'거래량 '+a.vol.toFixed(1)+'배');
    return {focus,info,risk};
  }
  function eligible(){
    if(demo)return data.latest.allow;
    const t=stamp(Date.now()),d=data.latest;
    return good&&d.timely&&d.allow&&t>=d.date+'1530'&&t<d.entry+'0900';
  }
  function status(){
    if(!data)return;
    const d=data.latest,active=eligible();
    const now=stamp(Date.now());
    const level=100*d.above/d.total;
    const gap=Math.abs(level-50);
    const distance=gap>0&&gap<.01?'0.01%p 미만':gap.toFixed(2)+'%p';
    const shortfall=Math.ceil(d.total/2)-d.above;
    const expired=!demo&&now>=d.entry+'0900';
    const stale=!demo&&(!good||now<d.date+'1530'||now>=d.entry+'1800');
    let msg,tone;
    if(stale){
      tone='unknown';
      msg=['확인 필요',good?'최신 종가 자료 대기':'최신 자료 확인 실패',
        good?'표시된 순위는 과거 자료입니다. 갱신 전에는 신규 진입을 보류하세요.':'연결을 확인하고 새로고침하세요. 신규 진입 수량은 표시하지 않습니다.'];
    }else if(!demo&&!d.timely){
      tone='unknown';
      msg=['확인 필요','장전 산출 기한이 지났습니다','사후 산출된 순위입니다. 신규 진입에 사용하지 마세요.'];
    }else if(!d.allow){
      tone='wait';
      msg=['관망','B는 오늘 신규 매수를 쉽니다',
        '시장 기준보다 '+distance+' 부족합니다. 순위는 참고만 하고 보유 종목의 손절선은 확인하세요.'];
    }else if(expired){
      tone='closed';
      msg=['시가 지남','신규 진입 시간 종료','시장 조건은 충족했지만 시가 진입 시간이 지났습니다. 보유 종목을 확인하세요.'];
    }else{
      tone='review';
      msg=['매수 검토','시장 조건을 충족했습니다','시가 갭 28% 초과 · 이미 보유 중 · 거래 불가 종목은 제외하세요.'];
    }
    const card=document.querySelector('.summary');
    card.dataset.tone=tone;paperStatus(stale,expired);
    showM(stale,expired);
    updatePattern(stale);
    updateSector(stale);
    window.jointView?.update({date:data.date,recipient:packet?.recipient,key,demo,good});
    ['badge','headline','reason'].forEach((id,i)=>text(id,msg[i]));
    text('listName',active?'검토 후보':'참고 순위');
    text('ratio',won(d.above)+' / '+won(d.total)+'종목 · '+(shortfall>0?'기준까지 '+shortfall+'종목':'기준 50% 충족'));
    text('share',level.toFixed(2)+'%');
    text('entry',label(d.entry)+' 시가 기준'+(demo?' · 연습':''));
    text('updated',demo?'가상 데이터':(good?'확인 '+formatTime(last)+' KST':'연결 확인 필요'));
    if(comparison?.update(data,paper,{stale,expired}))list();
    calculate();
  }
  function display(d){
    $('chart').close();
    const initial=!data;
    review=null;reviewChecked=0;
    $('reviewHub').hidden=true;$('reviewHub').replaceChildren();
    data=d;paper=demo?{...demoPaper(d),m:mDemo(d)}:null;
    mDisplayKey='';
    comparison?.swap(demo);
    if(initial)showTab(sector&&location.hash==='#sector'?'sector':pattern&&location.hash==='#pattern'?'pattern':comparison&&['#compare','#paper','#research'].includes(location.hash)?'compare':'picks',false);
    text('paperBadge','');text('paperState','모의 기록 확인 중…');
    $('paperPicks').replaceChildren();$('paperLog').replaceChildren();
    if(paper)renderLedger();else fetchPaper();
    if(!demo)fetchStats();
    $('gate').hidden=true;$('board').hidden=false;$('exit').hidden=false;$('demo').hidden=!demo;
    text('exit',demo?'예시 닫기':'잠그기');
    const a=d.latest;
    text('date',fmt(d.date)+' 종가');text('entry',label(a.entry)+' 시가 기준');

    const pts=d.breadth.map((v,i)=>[4+312*i/(d.breadth.length-1),74-v*.7]);
    const line='M'+pts.join(' L');
    $('trend').setAttribute('d',line);$('area').setAttribute('d',line+' L316 78H4Z');
    $('dot').setAttribute('cx',316);$('dot').setAttribute('cy',pts.at(-1)[1]);
    text('historyLabel','최근 '+pts.length+'거래일');
    $('checks').replaceChildren();
    if(demo)text('checks','실제 검증 결과는 개인 키로 열면 확인할 수 있습니다.');
    for(const [prefix,title] of [['top10','TOP 10'],['all','전체 적격 종목']]){
      for(const [band,desc] of [['under50','50점 미만'],['50to59','50~59점'],['60plus','60점 이상']]){
        const z=d.checks[prefix+'_'+band];
        if(z)$('checks').append(row(title+' · '+desc+' ('+won(z[0])+'건)', '과거 '+pct(z[1])+' → 후속 '+pct(z[2])));
      }
    }
    if(demo){$('capital').value='10,000,000';$('cash').value='4,000,000'}
    filter='all';select(a.stocks[0]);book();status();
  }
  const tabs=['picks','compare','book','info'];
  // Only request the independent report while its tab is visible.
  const pattern=window.EngiPattern;
  let patternStale=true;
  function updatePattern(stale=patternStale){
    patternStale=stale;
    if(pattern&&data&&!$('patternView').hidden){
      pattern.update({date:data.date,key,recipient:packet?.recipient,demo,stale});
    }
  }
  if(pattern){
    tabs.push('pattern');
    $('patternTab').hidden=false;
  }
  const sector=window.EngiSector;
  let sectorStale=true;
  function updateSector(stale=sectorStale){
    sectorStale=stale;
    if(sector&&data&&!$('sectorView').hidden){
      sector.update({date:data.date,key,recipient:packet?.recipient,demo,stale});
    }
  }
  if(sector){
    tabs.push('sector');
    $('sectorTab').hidden=false;
  }
  function showTab(name,link=true){
    for(const t of tabs){
      $(t+'View').hidden=t!==name;$(t+'Tab').setAttribute('aria-pressed',t===name);
    }
    $('pulse').hidden=name!=='picks';$('mDesk').hidden=name!=='picks';$('jointDesk').hidden=name!=='picks';
    $('comparePeek').hidden=!comparison||name!=='picks';
    if(name==='pattern')updatePattern();
    else pattern?.clear();
    if(name==='sector')updateSector();
    else sector?.clear();
    if(link)history.replaceState(null,'',location.href.split('#')[0]+
      (name==='compare'?comparison.address():name==='pattern'?'#pattern':name==='sector'?'#sector':''));
  }
  for(const t of tabs)$(t+'Tab').onclick=()=>showTab(t);
  function visiblePick(s,i){
    if(filter==='focus')return focusInfo(s,i).focus;
    return filter==='new'?!s.previous:filter==='up'?s.previous>i+1:true;
  }
  function list(){
    $('rows').replaceChildren();
    document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.filter===filter));
    data.latest.stocks.forEach((s,i)=>{
      if(!visiblePick(s,i))return;
      const btn=action('',()=>{select(s);openChart(s)});
      btn.className='grid';btn.setAttribute('aria-pressed',selected===s);
      const stock=el('span',s.name),price=el('span',won(s.close)),a=stats(s);
      stock.append(el('small',(s.market==='KOSPI'?'코스피':'코스닥')+' · '+s.code+(s.previous===0?' · 신규':s.previous>i+1?' · ▲'+(s.previous-i-1):'')));
      price.append(el('small',change(s.change),sign(s.change)));
      btn.append(el('span',i+1),stock,price,el('span',a?a[0]:'—','score'+(!a||a[0]<50?' low':'')),el('span',a?pct(a[1]):'—',a?sign(a[1]):''));
      const {focus,info,risk}=focusInfo(s,i);
      const signals=el('span','','markers');
      if(focus)signals.append(el('span','★ 주목','watchFlag'));
      for(const msg of info)signals.append(el('span',msg,'factFlag'));
      for(const msg of risk)signals.append(el('span',msg,'riskFlag'));
      comparison?.marker(s.code,signals);
      if(signals.childElementCount)btn.append(signals);
      $('rows').append(btn);
    });
    const n=$('rows').childElementCount;text('count',n);
    if(!n)$('rows').append(el('p',filter==='focus'&&!paper?'주목 조건 확인 대기':'해당 종목이 없습니다.','empty'));
  }
  let chartCache,chartTask;
  async function loadCharts(date){
    for(const [i,url] of ['https://raw.githubusercontent.com/'+ROOT+'/main/chart-latest.json?v=2&d='+date,
      'https://api.github.com/repos/'+ROOT+'/contents/chart-latest.json?ref=main'].entries()){
      try{
        const res=await fetch(url,{credentials:'omit',cache:'no-store',signal:AbortSignal.timeout(30000),
          headers:i?{Accept:'application/vnd.github.raw+json'}:{}});
        if(!res.ok)continue;
        const item=await res.json();
        if(item.date!==date||!['engistock.chart.1','engistock.chart.2'].includes(item.version)||item.recipient!==packet.recipient)continue;
        const decoded=await decrypt(key,item,true);
        if(data.date===date)chartCache=decoded;
        return decoded;
      }catch{}
    }
    throw Error('chart');
  }
  function setPager(s,held,shadow,comparisonOrder){
    const group=comparisonOrder||(shadow==='M'?paper.m.next.items:shadow==='vcp'?paper.next.vcp:shadow?paper.next.watch:held?trades.filter(t=>!t.sale):data.latest.stocks.filter(visiblePick));
    const at=group.indexOf(s);
    $('pager').hidden=group.length<2||at<0;
    text('chartPosition',(comparisonOrder?'비교':shadow==='M'?'M':shadow==='vcp'?'VCP':shadow?'반등':held?'보유':'후보')+' '+(at+1)+' / '+group.length+' · 좌우로 밀기');
    for(const [id,offset] of [['prevChart',-1],['nextChart',1]]){
      const item=group[at+offset];
      $(id).disabled=!item||at<0;
      $(id).onclick=()=>{
        if(!item||at<0)return;
        if(!held&&!shadow)select(item);
        openChart(item,held?item:null,shadow,comparisonOrder);
      };
    }
  }
  async function openChart(s,held,shadow=false,comparisonOrder=null){
    setPager(s,held,shadow,comparisonOrder);
    const d=data,code=s.code;
    const trade=held||trades.find(t=>!t.sale&&t.code===code);
    const cost=trade?trade.cost:value('open');
    const levels=!shadow&&cost>0&&cost<1e9?[cost,trade?trade.line:Math.floor(cost*(1-s.stop)+1e-7),trade?X.target(trade):Math.ceil(cost*115/100)]:[];
    const ticket=window.candles.begin(s,fmt(d.date),demo,!!held||shadow);
    $('chartLinks').replaceChildren(stockLinks(code));
    try{
      let chart;
      if(demo){
        const pick=d.latest.stocks.find(item=>item.code===code);
        if(!pick)throw Error();
        chart=chartCache?.stocks?.[code]?[chartCache.days,...chartCache.stocks[code]]:window.candles.sample(pick,d.stocks[code][1][1][0]);
      }
      else{
        if(chartCache?.date!==d.date){
          if(!chartTask)chartTask=loadCharts(d.date).finally(()=>chartTask=null);
          await chartTask;
        }
        const pair=chartCache?.stocks[code];
        if(chartCache?.date!==d.date||!pair||pair[1].at(-1)[3]!==d.stocks[code]?.[0]||
          pair[1].at(-1)[7]!== (d.stocks[code]?.[1]?.[1]?.[0]??null))throw Error();
        chart=[chartCache.days.slice(-pair[1].length),...pair];
      }
      const pattern=shadow==='M'?{...s,cut:paper.m.next.upCut}:null;
      if(pattern&&demo)chart=window.candles.sample(pattern,d.stocks[code][1][1][0],true);
      window.candles.show(ticket,chart,levels,!!trade,pattern);
    }catch{window.candles.failed(ticket)}
  }
  $('chartBtn').onclick=()=>openChart(selected);
  $('toPlan').onclick=()=>{$('chart').close();showTab('picks');$('plan').scrollIntoView({block:'start'})};
  function stockLinks(code){
    const box=el('div','','stockLinks');
    if(demo||!/^[A-Z0-9]{6}$/.test(code))return box;
    const copy=action('종목코드 복사',async()=>{
      try{
        await navigator.clipboard.writeText(code);
        copy.textContent=code+' 복사됨';
        setTimeout(()=>copy.textContent='종목코드 복사',2500);
      }catch{window.prompt('나무 종목 검색에 붙여넣을 코드를 복사하세요.',code)}
    });
    const chart=el('a','웹 차트 ↗');
    chart.href='https://www.tradingview.com/chart/?symbol=KRX:'+code;
    chart.target='_blank';chart.rel='noopener noreferrer';
    chart.title='TradingView · '+code;
    if(/Android/i.test(navigator.userAgent)||navigator.userAgentData?.platform==='Android'){
      // Official launch scheme on mynamuhbegin.com and verified Android package
      // from link.mynamuh.com/.well-known/assetlinks.json. No trading parameters.
      const app=el('a','코드 복사 후 나무 열기 ↗','namuh');
      app.href='intent://#Intent;scheme=txsmart;package=com.wooriwm.txsmart;S.browser_fallback_url=https%3A%2F%2Fplay.google.com%2Fstore%2Fapps%2Fdetails%3Fid%3Dcom.wooriwm.txsmart;end';
      const hint=el('small','나무 앱 종목 검색창에 '+code+' 붙여넣기');
      hint.setAttribute('role','status');
      app.onclick=async event=>{
        event.preventDefault();
        try{
          await navigator.clipboard.writeText(code);
        }catch{
          hint.textContent='복사가 차단됐어요. 종목코드 복사 버튼을 이용하세요.';
          return;
        }
        if(app.isConnected)location.assign(app.href);
      };
      box.append(app,hint);
    }
    box.append(copy,chart);
    return box;
  }
  function select(s){
    $('links').replaceChildren(stockLinks(s.code));
    selected=s;list();
    text('company',s.name);text('ticker',s.market+'  /  '+s.code);text('price','기준 종가 '+money(s.close)+'  ·  손절 폭 '+(100*s.stop).toFixed(1)+'%');
    const a=stats(s);
    text('score',score(a));$('score').classList.toggle('low',!a||a[0]<50);
    text('mean',a?'과거 평균 '+pct(a[1]):'산출 보류');
    text('stats',a?'흑자 '+a[2]+'% · '+won(a[3])+'건 · '+won(a[4])+'일 · 제외 '+won(a[5])+'건':'유사 사례가 100건 또는 40일 미만입니다.');
    const check=a&&data.checks['top10_'+(a[0]<50?'under50':a[0]<60?'50to59':'60plus')];
    text('recent',check?'2026년 같은 점수대 TOP 10 평균 '+pct(check[2])+' · '+won(check[0])+'건':'');
    $('open').value=s.close;$('held').checked=trades.some(t=>t.code===s.code&&!t.sale);
    calculate();
  }
  function calculate(){
    if(!selected)return;
    const s=selected,p=value('open'),capital=value('capital'),cash=value('cash'),risk=Number($('risk').value);
    const valid=p>0&&p<1e9,stop=Math.floor(p*(1-s.stop)+1e-7);
    text('stop',valid?money(stop):'—');text('take',valid?money(Math.ceil(p*115/100)):'—');
    const high=p*100>s.close*128;
    text('gap',!valid?'가격을 입력하세요.':high?'갭 28% 초과 · 제외':'종가 대비 '+change(p/s.close-1)+' · 예상가 기준');
    const open=trades.filter(t=>!t.sale);
    const reason=!eligible()?($('badge').textContent==='관망'?'관망일에는 신규 매수 수량을 표시하지 않습니다.':'지금은 신규 진입 수량을 계산하지 않습니다.'):!valid||high?'진입 가격 조건을 확인하세요.':
      open.some(t=>t.code===s.code)||$('held').checked?'보유 또는 거래 제한 종목입니다.':open.length>=10?'보유 기록이 10건 이상입니다.':
      !capital||!cash?'계좌 평가액과 매수 가능 현금을 입력하세요.':'';
    const n=reason?0:Math.floor(Math.min(capital/10/p,cash/p,risk?capital*risk/(p-stop):Infinity));
    text('qty',reason?'—':won(n)+'주');text('amount',reason?'—':money(n*p));text('loss',reason?'—':money(n*(p-stop)));
    const half=comparison?.plan(s.code);
    $('trimQty').hidden=!!reason||!half;
    text('trimQty',reason||!half?'':'비중 축소형 비교 · 5% 한도 시 최대 '+won(Math.min(n,Math.floor(capital*.05/p)))+'주');
    text('guard',reason||(!n?'한도 내 매수 가능한 수량이 없습니다.':stats(s)?.[1]<0?'과거 유사 신호의 평균이 음수입니다.':!stats(s)?'과거 표본이 부족합니다.':'비용·갭 하락에 따라 실제 손실이 커질 수 있습니다.'));
  }
  for(const id of ['capital','cash','open','held','risk'])$(id).oninput=calculate;
  document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{filter=b.dataset.filter;list()});
  $('back').onclick=()=>document.querySelector('.ranks').scrollIntoView();
// Replay plans against validated end-of-day bars. Only the user records fills.
const ExitDesk = (() => {
  const plans = {
    B:['B · 기본','+15% 전량, 등록 손절선 이하 종가 또는 20거래일 만기'],
    M60:['M · 60일선','+30% 절반 익절 후 60일선 종가 이탈 시 잔량 정리'],
    ALL:['M · 전량 익절','+30% 전량 익절'],
    SPLIT:['M · 20일선과 60일선','+30%에 50%, 20일선 이탈에 25%, 60일선 이탈에 잔량'],
    SPEED:['M · 속도별 전량 또는 절반','10일 이내 전량, 11~20일 절반 익절 후 60일선 추적'],
    BLEND:['M · 속도별 70% 또는 30%','10일 이내 70%, 11~20일 30% 익절 후 60일선 추적'],
    M20:['M · 20일선','+30% 절반 익절 후 20일선 종가 이탈 시 잔량 정리'],
    W1:['M · 1주 저점','절반 익절 후 매주 주간 저가의 99%로 보호선 상향'],
    W2:['M · 2주 저점','절반 익절 후 격주 2주 저가의 99%로 보호선 상향']
  };
  const plan=t=>t.model||'B', isM=t=>plan(t)!=='B';
  const ymd=s=>s.replaceAll('-','');
  function validDay(s) {
    if(typeof s!=='string'||!/^20\d\d-\d\d-\d\d$/.test(s))return false;
    const d=new Date(s);
    return !isNaN(d)&&d.toISOString().slice(0,10)===s;
  }
  const fills=t=>t.fills||[];
  const sold=t=>fills(t).reduce((n,x)=>n+x.qty,0);
  const left=t=>t.sale?0:t.shares-sold(t);
  const realized=t=>fills(t).reduce((n,x)=>n+(x.price-t.cost)*x.qty,0)+(t.sale?(t.sale.price-t.cost)*(t.shares-sold(t)):0);
  const target=t=>Math.ceil(t.cost*(isM(t)?130:115)/100);
  const threshold=t=>Math.floor(t.cost*90/100);
  const asISO=s=>s.slice(0,4)+'-'+s.slice(4,6)+'-'+s.slice(6);
  function check(t,day,amount) {
    if(typeof plan(t)!=='string'||!Object.hasOwn(plans,plan(t))||
      (t.atOpen!==undefined&&typeof t.atOpen!=='boolean')||!Array.isArray(fills(t)))return false;
    let last=t.bought;
    for(const f of fills(t)){
      if(!f||!amount(f.qty)||!amount(f.price)||!day(f.day)||f.day<last||t.sale&&f.day>t.sale.day)return false;
      last=f.day;
    }
    if(sold(t)>=t.shares)return false;
    if(t.bars!==undefined) {
      if(!Array.isArray(t.bars)||t.bars.length>6000)return false;
      let prev='';
      for(const b of t.bars) {
        if(!Array.isArray(b)||b.length!==6||typeof b[0]!=='string'||!/^20\d{6}$/.test(b[0])||
          !day(asISO(b[0]))||b[0]<=prev||!b.slice(1,4).every(v=>Number.isFinite(v)&&v>0)||
          b[1]<b[3]||b[2]>b[3]||!b.slice(4).every(v=>v===null||Number.isFinite(v)&&v>0))return false;
        prev=b[0];
      }
    }
    return true;
  }
  // [session, high, low, close, MA20, MA60]. Retain just enough prices for rollover.
  function merge(t,chart,quote,date) {
    const pair=chart?.stocks?.[t.code];
    if(!quote||!pair||!pair[1]?.length||chart.date!==date||chart.days.at(-1)!==date||
      pair[1].at(-1)[3]!==quote[0]||pair[1].at(-1)[7]!== (quote[1]?.[1]?.[0]??null))
      throw Error('종목 일봉과 기준 종가 대조 필요');
    const [prior,rows]=pair,days=chart.days.slice(-rows.length);
    if(rows.length!==days.length||prior.some(v=>!(Number.isFinite(v)&&v>0)))throw Error('일봉 연속성 확인 필요');
    const prices=prior.slice(),sum=n=>prices.length<n?null:prices.slice(-n).reduce((a,b)=>a+b,0)/n;
    const fresh=rows.map(([o,h,l,c,v],i)=>{
      if(![o,h,l,c,v].every(p=>Number.isFinite(p)&&p>0)||l>Math.min(o,c)||h<Math.max(o,c)||i&&days[i]<=days[i-1])
        throw Error('거래정지·가격 기준 확인 필요');
      prices.push(c);return [days[i],h,l,c,sum(20),sum(60)];
    });
    const old=t.bars||[];
    if(old.length&&old.at(-1)[0]>date)throw Error('저장된 일봉보다 오래된 자료');
    const join=old.findIndex(a=>a[0]===days[0]);
    const start=ymd(t.bought);
    if(days[0]<=start)return fresh;
    if(join<0||old[0][0]>start)throw Error('매수일부터 이어지는 일봉 부족 · 이전 백업 확인');
    // Do not bridge a halt, a split or a changed calendar.
    old.slice(join).forEach((b,j)=>{
      if(!fresh[j]||b.slice(0,4).some((v,k)=>v!==fresh[j][k]))
        throw Error('겹치는 일봉 불일치 · 분할·수정주가 확인');
      for(const k of [4,5])if(fresh[j][k]===null)fresh[j][k]=b[k];
    });
    return old.slice(0,join).concat(fresh);
  }
  function week(d) {
    const date=new Date(asISO(d));
    return Math.floor((date.getTime()/86400000+3)/7);
  }
  function replay(t,bars,nextDay) {
    const id=plan(t),m=isM(t),start=bars.findIndex(a=>a[0]===ymd(t.bought));
    if(start<0)throw Error('매수일 일봉 부족 · 날짜와 거래정지 확인');
    const total=t.shares,events=[],base=target(t),wide=id==='W1'||id==='W2';
    let touch=0,floor=0,finish=false,break20=false,weak=false,weeks=[],caution=false,peak=0;
    const record=(d,n,why,when)=>{
      const q=Math.max(0,Math.min(total,n));
      if(q>(events.at(-1)?.q||0)) events.push({d,q,why,when});
      if(q===total)finish=true;
    };
    const final=(d,why,when='다음 시가')=>record(d,total,why,when);
    const lowMap=new Map();
    const portion=p=>total===1?1:Math.min(total-1,Math.max(1,Math.floor(total*p/100)));
    for(let i=0;i<bars.length;i++){
      const [d,h,l,c,a20,a60]=bars[i],j=i-start+1,w=week(d);
      lowMap.set(w,Math.min(l,lowMap.get(w)??Infinity));
      if(j<1||finish)continue;
      const high=j===1&&!t.atOpen?c:h;
      if(j===1&&!t.atOpen&&h>=base&&c<base)caution=true;
      peak=Math.max(peak,high);
      if(!touch) {
        if(high>=base){
          touch=j;
          const p=(!m||id==='ALL'||id==='SPEED'&&j<=10)?100:id==='BLEND'?(j<=10?70:30):50;
          record(d,p===100?total:portion(p),'+'+(m?30:15)+'% 도달','당일 목표가');
          if(finish)continue;
        } else {
          if(j===3)weak=c<=t.cost;
          if(j>=20)final(d,'20일 만기','당일 종가');
          else if(c<=t.line)final(d,'종가 손절선 이하');
          else if(m&&j===5&&weak&&c<=t.cost)final(d,'3·5일 종가가 모두 매수가 이하');
          continue;
        }
      }
      if(wide){
        if(floor&&l<=floor){final(d,'주간 보호선 도달','장중 체결 확인');continue}
        const nxt=bars[i+1]?.[0]||nextDay;
        if(nxt&&week(nxt)>w){
          const n=id==='W1'?1:2;
          if(week(bars[0][0])===w&&new Date(asISO(bars[0][0])).getUTCDay()!==1)throw Error('첫 주 저가 확인에 필요한 이전 일봉 부족');
          weeks.push(lowMap.get(w));
          if(!(weeks.length%n))floor=Math.max(floor,.99*Math.min(...weeks.slice(-n)));
        }
      } else {
        if(id!=='M20'&&a60===null||['SPLIT','M20'].includes(id)&&a20===null)throw Error('목표 도달 후 이평선 이력 부족');
        if(id!=='M20'&&c<a60)final(d,'60일선 종가 이탈');
        else if(id==='M20'&&c<a20)final(d,'20일선 종가 이탈');
        else if(id==='SPLIT'&&!break20&&c<a20){
          break20=true;record(d,portion(75),'20일선 종가 이탈','다음 시가');
        }
      }
    }
    const due=events.at(-1),last=bars.at(-1),age=bars.length-start;
    return {age,events,due,qty:Math.min(left(t),Math.max(0,(due?.q||0)-sold(t))),touch,
      finish,break20,floor,weak,caution,peak,last,base,wide};
  }
  return {plan,plans,isM,validDay,ymd,asISO,sold,left,realized,target,threshold,check,merge,replay};
})();

  const vaultID=ROOT+'.trades.v1';
  let version=0,editing=null;
  function validTrade(t){
    const day=x=>X.validDay(x)&&x<=today();
    const amount=n=>Number.isSafeInteger(n)&&n>0&&n<1e9;
    return !!t&&X.check(t,day,amount)&&typeof t.code==='string'&&/^[A-Z0-9]{6}$/.test(t.code)&&typeof t.name==='string'&&t.name.trim()&&t.name.length<=36&&day(t.bought)&&
      amount(t.cost)&&amount(t.shares)&&t.shares<=9999999&&amount(t.line)&&t.line<t.cost&&
      (!t.sale||amount(t.sale.price)&&day(t.sale.day)&&t.sale.day>=t.bought);
  }
  async function loadTrades(){
    if(demo)return;
    const box=await localKey('get',null,vaultID);
    version=box?.version||0;
    if(!box){trades=[];return}
    const clear=await crypto.subtle.decrypt({name:'AES-GCM',iv:box.iv},box.key,box.cipher);
    const decoded=JSON.parse(new TextDecoder().decode(clear));
    if(!Array.isArray(decoded)||!decoded.every(validTrade))throw Error('invalid');
    trades=decoded;
  }
  async function store(next,quiet=false){
    const observed=version;
    if(!quiet&&syncing)throw Error('sync');
    if(!next.every(validTrade))throw Error('invalid');
    if(!demo){
      if(failed)throw Error();
      const save=async()=>{
        const old=await localKey('get',null,vaultID);
        if(observed!==version||(old?.version||0)!==version)throw Error('conflict');
        const k=old?.key||await crypto.subtle.generateKey({name:'AES-GCM',length:256},false,['encrypt','decrypt']);
        const iv=crypto.getRandomValues(new Uint8Array(12));
        const cipher=await crypto.subtle.encrypt({name:'AES-GCM',iv},k,new TextEncoder().encode(JSON.stringify(next)));
        await localKey('set',{key:k,iv,cipher,version:version+1},vaultID);
        version++;
      };
      if(navigator.locks)await navigator.locks.request(vaultID,save);else await save();
    }
    if(quiet){next.forEach((t,i)=>{if(t!==trades[i])trades[i].bars=t.bars});return}
    trades=next;$('trade').close();book();list();status();$('held').checked=trades.some(t=>t.code===selected.code&&!t.sale);calculate();
    showTab('book');
  }
  const X=ExitDesk;
  let failedChart=null, waitingChart=null, syncing=false, practicing=false;
  const titleFor=t=>X.plans[X.plan(t)][0];
  function examples(d){
    const stocks={};
    let days;
    for(const s of d.latest.stocks){
      const sample=window.candles.sample(s,d.stocks[s.code][1][1][0]);
      days=sample[0];
      if(practicing&&s.code==='X00000'){
        sample[1].fill(34300);
        const path=[35200,35300,35700,35900,37600,39100,38800,40200,40700,41300,43500,44600,46000,47200,48700,50400,52000,50100,49600,48200];
        let o=34500;
        sample[2].forEach((b,i)=>{
          const c=i<40?34500:path[i-40];if(i===40)o=35000;
          b.splice(0,4,o,Math.max(c,o)+220,Math.min(c,o)-160,c);o=c;
        });
        d.stocks[s.code][3]=sample[2].slice(-d.dates.length).reverse().map(a=>a[3]);
      }
      stocks[s.code]=sample.slice(1);
    }
    return {date:d.date,days,stocks};
  }
  function practice(){
    if(key||data)return;
    demo=true;practicing=true;key=null;note('');$('refresh').hidden=true;
    const d=preview();chartCache=examples(d);
    const dates=chartCache.days;
    trades=[{model:'M60',code:'X00000',name:d.latest.stocks[0].name,bought:iso(dates.at(-20)),cost:35000,
      shares:100,line:31500,atOpen:true,fills:[{day:iso(dates.at(-8)),qty:50,price:45500}]},
      {model:'B',code:'X00001',name:d.latest.stocks[1].name,bought:iso(dates.at(-4)),cost:15100,shares:20,line:13900}];
    display(d);showTab('book');$('bookView').scrollIntoView({block:'start'});
  }
  $('tryDesk').onclick=practice;
  $('viewRules').onclick=()=>{$('methods').showModal();$('methods').scrollTop=0};
  $('viewMethods').onclick=$('viewRules').onclick;
  $('closeMethods').onclick=()=>$('methods').close();
  function syncBars(){
    if(!trades.some(t=>!t.sale)||failed||syncing)return;
    if(demo&&!chartCache)chartCache=examples(data);
    if(!demo&&good&&chartCache?.date!==data.date&&waitingChart!==data&&failedChart!==data){
      const d=data;waitingChart=d;
      if(!chartTask)chartTask=loadCharts(d.date).finally(()=>chartTask=null);
      chartTask.then(()=>{
        if(data===d&&chartCache?.date!==d.date)failedChart=d;
      }).catch(()=>{if(data===d)failedChart=d}).finally(()=>{
        if(waitingChart===d)waitingChart=null;
        if(data===d)book();
      });
      return;
    }
    if(demo||!good||chartCache?.date!==data.date||$('trade').open)return;
    const next=trades.map(t=>{
      if(t.sale||X.ymd(t.bought)>data.date)return t;
      try{
        const bars=X.merge(t,chartCache,data.stocks[t.code],data.date);
        if(JSON.stringify(bars)!==JSON.stringify(t.bars))return {...t,bars};
      }catch{}
      return t;
    });
    if(next.some((t,i)=>t!==trades[i])){
      syncing=true;
      store(next,true).catch(()=>{note('일봉 보관 실패 · 다른 탭의 변경이나 기기 저장 공간을 확인하고 다시 여세요.')})
        .finally(()=>{syncing=false});
    }
  }
  const addText=(p,s,cls='')=>p.append(el('p',s,cls));
  const showPrice=p=>p==null?'자료 부족':p.toLocaleString('ko-KR',{maximumFractionDigits:2})+'원';
  function summarize(t,p){
    const real=X.realized(t);
    if((t.fills||[]).length||t.sale){
      const history=el('details','','executions');
      history.append(el('summary','실현손익 '+money(real)+' · 체결 내역'));
      (t.fills||[]).forEach((f,i)=>{
        const cell=row(f.day+' · '+won(f.qty)+'주',money(f.price));
        cell.append(action('정정',()=>edit(t,true,null,i)));
        history.append(cell);
      });
      if(t.sale)history.append(row(t.sale.day+' · 잔량 '+won(t.shares-X.sold(t))+'주',money(t.sale.price)));
      p.append(history);
    }
    if(t.sale)p.append(row('최종 수익률 · 비용 전',pct(100*real/(t.cost*t.shares))));
  }
  function scenarios(t,parent,r,bars){
    const panel=el('details','','executions');
    panel.append(el('summary','이 종목으로 매도 전략 비교'));
    addText(panel,'매수일부터 같은 일봉에 각 규칙을 적용한 가상 잔량입니다. 기록한 실제 체결과 분리해 계산합니다.');
    for(const model of ['ALL','M60','SPLIT','SPEED','BLEND','W1','W2']){
      const sample={...t,fills:[],model};
      let result;
      try{
        const z=X.replay(sample,bars,data.latest.entry);
        result=z.due?short(z.due.d)+' 신호 후 '+won(t.shares-z.due.q)+'주':'첫 신호 대기';
        if(!z.finish&&z.wide&&z.floor)result+=' · 보호선 '+showPrice(z.floor);
      }catch{result='판정 보류'}
      panel.append(row((model===X.plan(t)?'● ':'')+titleFor(sample).replace('M · ',''),result));
    }
    if(r.touch&&!r.finish){
      const close=r.last[3],rem=X.left(t);
      addText(panel,'도달 이후 고가 대비 현재 종가 '+pct((close/r.peak-1)*100)+' · 잔량 기준 평가액 차이 '+money((close-r.peak)*rem));
      if(bars.length>=59){
        for(const period of [20,60]){
          // C(t+1) < SMA(t+1) iff C(t+1) < mean of last n-1 closes.
          const line=bars.slice(1-period).reduce((s,b)=>s+b[3],0)/(period-1);
          panel.append(row('다음 종가가 '+period+'일선 밑이 되는 기준',money(Math.ceil(line)-1)+' 이하'));
        }
        addText(panel,'원 단위로 계산한 다음 거래일 종가 조건입니다. 장중 저가와 체결가는 별도입니다.');
      }
    }
    parent.append(panel);
  }
  // Start at the first close below the 20-day average on or after +30%.
  // The five following sessions are a watch window, never an assumed fill.
  function reclaim20(bars,start){
    const below=b=>Number.isFinite(b[4])&&b[3]<b[4];
    const hit=bars.findIndex((b,i)=>i>=start&&below(b));
    if(hit<0)return null;
    const later=bars.slice(hit+1);
    const recovery=later.findIndex(b=>Number.isFinite(b[4])&&b[3]>b[4])+1;
    return {date:bars[hit][0],elapsed:later.length,recovery,below:below(bars.at(-1))};
  }
  function showReclaim(p,t,r,bars){
    if(!r.touch||r.finish||r.wide||!X.isM(t))return false;
    const watch=reclaim20(bars,bars.length-r.age+r.touch-1);
    if(!watch)return false;
    let state;
    const {date,elapsed,recovery,below}=watch;
    if(recovery)state=(recovery>5?'늦은 회복 · ':'')+'D+'+recovery+' 재돌파'+(below?' · 현재 다시 아래':'');
    else if(elapsed>=5)state='5일 내 미회복 · D+'+elapsed+' 관찰 중';
    else state=elapsed?'D+'+elapsed+' / 5 · 재돌파 대기':'이탈 당일 · 다음 5거래일 관찰';
    const warn=below||(!recovery&&elapsed>=5);
    addText(p,short(date)+' 20일선 첫 이탈 · '+state+' · 매도 계획 유지',warn?'execWatch':'reclaim');
    return warn;
  }

  function inspect(t,p) {
    const q=data.stocks[t.code],buy=X.ymd(t.bought),m=X.isM(t);
    const rem=X.left(t);
    const notice=(s)=>{addText(p,s,'execFlag');return true};
    const stale=!demo&&(!good||stamp(Date.now())<data.date+'1530'||stamp(Date.now())>=data.latest.entry+'1800');
    p.append(row('초기 손절선 '+money(t.line),(m?'+30%':'+15%')+' 기준 '+money(X.target(t))));
    if(buy>data.date)return notice('매수일 종가 대기 · '+fmt(data.date)+' 기준');
    if(!q)return notice('기준일 시세 없음 · 코드와 거래정지 확인');
    const [close,a,prev,history]=q;
    const prior=a?.[1]&&prev?.[1]?a[1][0]-prev[1][0]:null;
    const gap=prior===null?'':prior===0?' · 전일 동일':' · 전일 대비 '+(prior>0?'+':'')+prior+'점';
    if(!m)addText(p,a?'현재 '+a[0]+'위 · '+score(a[1])+gap+(a[1]?' · 과거 평균 '+pct(a[1][1]):''):'오늘 B 순위와 점수 없음');
    if(stale&&q&&close>0)p.append(row('참고 종가 · '+fmt(data.date),money(close)));
    if(stale)return notice(fmt(data.date)+' 과거 자료 · 갱신 전 매도 판단 보류');
    const idx=data.dates.indexOf(buy),age=idx<0?0:data.dates.length-idx;
    let r,bars;
    try{
      bars=chartCache?.date===data.date?X.merge(t,chartCache,q,data.date):
        t.bars?.at(-1)?.[0]===data.date&&t.bars.at(-1)[3]===close?t.bars:null;
      if(!bars)throw Error(waitingChart===data?'일봉 받는 중…':'일봉 조회 실패 · 새로고침 필요');
      r=X.replay(t,bars,data.latest.entry);
    }catch(err){
      if(!m&&age&&history.length>=age){
        const hit=history.slice(0,age).reverse().findIndex(c=>c<=t.line);
        if(hit>=0)addText(p,fmt(data.dates[idx+hit])+' 손절선 이하 마감 · 이전 장중 익절 여부 확인','execFlag');
        else if(close>=X.target(t))addText(p,'종가가 익절 기준 이상 · 체결 확인','execFlag');
        else if(age>=20)addText(p,'20거래일 보유 기한 도달 · 청산 확인','execFlag');
      }
      return notice(err.message+' · 종합 판정 보류');
    }
    const pnl=rem*(close-t.cost);
    const info=el('div','','deskStats');
    for(const [key,val,cls] of [['종가 · '+short(data.date),money(close),''],['잔량 평가손익',money(pnl),sign(pnl)],
      ['실현 포함 수익률',pct((pnl+X.realized(t))*100/(t.cost*t.shares)),sign(pnl+X.realized(t))]]){
      const sub=el('div');sub.append(el('small',key),el('b',val,cls));info.append(sub);
    }
    p.append(info);
    const badge=el('div','','steps');
    badge.append(el('span',r.age+'거래일째'));
    if(m)badge.append(el('span',r.touch?'+'+30+'% · '+r.touch+'일째 도달':r.finish?'목표 전 종료 조건':'M3 · 목표 전'));
    if(r.touch&&!r.finish&&m)badge.append(el('span',r.wide?'주간 저점 추적':'M4 · 잔량 추적'));
    p.append(badge);
    if(m){
      const [,,,c,ma20,ma60]=r.last;
      p.append(row('20일선 '+showPrice(ma20),'60일선 '+showPrice(ma60)));
      if(r.wide&&r.touch)addText(p,r.floor?'다음 장 보호선 '+showPrice(r.floor)+' · 하향 조정 없음':'주간 보호선 산출 대기');
      if(r.touch&&!r.finish&&!r.wide&&ma60&&c<ma20&&X.plan(t)!=='M20'&&X.plan(t)!=='SPLIT')
        addText(p,'20일선 아래 · 선택한 60일선 규칙에서는 관찰만 합니다.','execWatch');
      if(r.touch)addText(p,r.touch<=10?'매수 후 10일 이내 도달':'매수 후 11~20일 도달','ruleRef');
      if(!r.touch&&!r.finish&&r.age>=3&&r.age<5)addText(p,r.weak?'3일 종가가 매수가 이하 · 5일 종가 재확인':'3일 종가가 매수가 초과 · 조기 청산 조건 해제','ruleRef');
      if(t.line!==X.threshold(t))addText(p,'사용자 지정 손절선 · 검증 기준과 다름','execWatch');
    }
    let check=false;
    if(showReclaim(p,t,r,bars))check=true;
    if(r.caution)check=notice('매수일 장중 고가가 목표 이상 · 매수 전후 순서 확인 필요. 첫날은 종가만 반영');
    if(r.touch&&t.shares===1)check=notice('1주 보유로 분할 불가 · 전량 기준으로 표시');
    if(r.events.length){
      const log=el('div','','historyLine');
      for(const e of r.events)log.append(el('div',short(e.d)+'　'+e.why+' · '+e.when+' · 누적 '+won(e.q)+'주'));
      p.append(log);
    }
    if(r.qty){
      const due=r.due;
      const late=due.d<data.date||due.when==='다음 시가'&&!demo&&stamp(Date.now())>=data.latest.entry+'0900';
      check=notice((late?'지난 신호 · ':due.when==='다음 시가'?short(data.latest.entry)+' 시가 기준 · ':'')+
        '체결 확인 '+won(r.qty)+'주 · 미기록 수량');
    }else if(!r.finish){
      if(!r.touch&&close<=t.line*1.02)check=notice('진입 손절선까지 2% 이내');
      else if(!r.touch&&r.age===19)check=notice('다음 거래일 목표 미달 시 종가 만기');
      else if(!m&&(!a?.[1]||prior!==null&&prior<=-10||a[1][1]<0))check=notice(!a?.[1]?'B 순위·표본 확인':prior<=-10?'점수 10점 이상 하락 · 조건 재점검':'유사 신호 평균 음수 · 조건 재점검');
      else addText(p,r.touch?'기록한 수량 반영 · 추가 청산 조건 미충족':'추가 매도 조건 미충족','execOk');
    }
    if(m&&review&&!demo&&!r.finish&&!r.touch){
      const ref=holdingReference(t,bars);if(ref)p.append(ref);
    }
    if(m)scenarios(t,p,r,bars);
    if(X.sold(t)!==(r.due?.q||0)&&!r.qty)addText(p,'등록한 체결 수량이 현재 계획보다 많습니다.','execWatch');
    if((t.fills||[]).some(f=>X.ymd(f.day)>data.date))check=notice('기준 종가 이후 체결 포함 · 다음 종가 갱신 필요');
    return check;
  }
  function book(){
    const open=trades.filter(t=>!t.sale);syncBars();
    text('bookCount',open.length);
    $('holdings').replaceChildren();$('sold').replaceChildren();
    if(!open.length)$('holdings').append(el('p',failed?'저장소를 열 수 없습니다. 브라우저 설정을 확인하세요.':'매수 내역을 등록하면 TOP 10에서 빠져도 여기서 추적합니다.','empty'));
    if(open.length===trades.length)$('sold').append(el('p','청산한 매매가 없습니다.','empty'));
    let attention=0;
    for(const t of trades){
      const pos=el('article','','position');
      const header=el('div','','deskHead');header.append(el('strong',t.name+' · '+t.code),el('span',titleFor(t),'planTag'));
      pos.append(header,el('p',t.bought+' 매수 · '+money(t.cost)+' × '+won(t.shares)+'주　잔량 '+won(X.left(t))+'주'));
      if(t.mSignal&&t.mSignal.code===t.code&&typeof t.mSignal.date==='string'&&/^20[0-9]{6}$/.test(t.mSignal.date))addText(pos,fmt(t.mSignal.date)+' 종가 기준 M 후보에서 등록');
      summarize(t,pos);
      if(!t.sale){
        pos.append(action('일봉 · 수급 · 점수 보기 ↗',()=>openChart(t,t)),stockLinks(t.code));
        if(inspect(t,pos))attention++;
        pos.append(action('매도 기록',()=>edit(t,true)));
      }
      pos.append(action(t.sale?'최종 매도 수정':'매수·전략 수정',()=>edit(t,!!t.sale)));
      $(t.sale?'sold':'holdings').append(pos);
    }
    const m=open.filter(X.isM).length;
    text('deskB',(open.length-m)+'건');text('deskM',m+'건');text('deskCount',attention+'건');
    text('deskAsOf',(demo?'연습 · ':'')+fmt(data.date)+' 종가 기준');
    $('attention').hidden=!attention;
    text('attention','보유 기록 '+attention+'건 확인 필요 · 매도 조건과 체결 확인 →');
    $('attention').onclick=()=>showTab('book');
  }
  let fillIndex=-1,sourceM=null;
  const buyIDs=['name','code','bought','cost','shares','line','model','atOpen'];
  for(const [k,[title]] of Object.entries(X.plans))$('model').add(new Option(title,k));
  function edit(t=null,sell=false,s=null,i=-1){
    editing=t;fillIndex=i;
    sourceM=s?.fromM?{code:s.code,date:s.signalDay,entry:s.entryDay}:null;
    const d=$('trade');
    text('formTitle',sell?(i>=0?'부분 체결 정정':t.sale?'최종 체결 수정':'매도 체결 기록'):t?'매수 기록 수정':'매수 기록');
    $('tradeForm').reset();$('sale').hidden=!sell;$('delete').hidden=!t;
    $('delete').textContent=sell?'이 체결 취소':'매매 기록 삭제';
    $('delete').hidden=sell?(i<0&&!t.sale):!t;
    buyIDs.forEach(id=>$(id).disabled=sell);
    $('buyFields').hidden=sell;
    for(const id of ['sellDay','soldPrice','soldQty'])$(id).required=sell;
    $('bought').max=$('sellDay').max=today();
    const f=i>=0?t.fills[i]:t?.sale;
    $('bought').value=t?.bought||today();$('sellDay').value=f?.day||today();$('sellDay').min=t?.bought||'';
    $('soldPrice').value=f?.price||'';
    $('soldQty').value=f?.qty||(t?.sale?t.shares-X.sold(t):'');
    $('soldQty').readOnly=!!t?.sale&&i<0;
    $('code').value=t?.code||s?.code||'';$('name').value=t?.name||s?.name||'';
    $('cost').value=t?.cost||'';$('shares').value=t?.shares||'';$('line').value=t?.line||'';
    $('model').value=t?X.plan(t):s?.fromM?'M60':'B';
    if(!t&&s?.fromM&&iso(s.entryDay)<=today())$('bought').value=iso(s.entryDay);$('atOpen').checked=t?.atOpen||false;
    let manual=!!t;
    function update(){
      const id=$('model').value,cost=value('cost'),m=id!=='B';
      if(!manual&&cost>0){
        const stop=s&&!s.fromM&&$('code').value===s.code?s.stop:null;
        $('line').value=m?X.threshold({cost}):t&&!X.isM(t)?t.line:stop?Math.floor(cost*(1-stop)+1e-7):'';
      }
      if(!cost&&!manual)$('line').value='';
      text('methodHint',X.plans[id][1]+(m?' · 3·5일 조기 청산 및 목표 전 20일 만기 적용. 손절선 기본 −10%.':' · 매수 당시 정한 손절선을 사용합니다.'));
      text('tradeNote',sell?t.name+' · '+(i>=0?'수량·일자 변경 시 최종 잔량도 함께 바뀝니다.':t.sale?'마지막 잔량 전부를 정리한 기록입니다.':'남은 '+won(X.left(t))+'주 중 실제로 체결된 수량만 입력하세요.'):s?.fromM?'M 후보입니다. 실제 매수일과 체결 단가를 확인하세요. 주문은 실행되지 않습니다.':'매수일을 1일로 계산합니다. 같은 종목을 추가 매수하면 따로 등록하세요. 주문은 실행되지 않습니다.');
    }
    $('cost').oninput=update;
    $('model').onchange=()=>{
      if(!t||($('model').value==='B')!==(!X.isM(t)))manual=false;
      if(t&&$('model').value===X.plan(t)){$('line').value=t.line;manual=true}
      update();
    };
    $('line').oninput=()=>manual=true;
    $('code').oninput=()=>{if(!t){manual=false;$('line').value='';$('name').value='';update()}};
    update();d.showModal();d.scrollTop=0;
  }
  $('record').onclick=()=>edit(null,false,selected);
  $('add').onclick=()=>edit();
  $('cancel').onclick=()=>$('trade').close();
  const saveError='저장하지 못했습니다. 다른 탭의 변경이나 브라우저 저장 권한을 확인하고 다시 열어 주세요.';
  function replaceOld(x){return trades.map(v=>v===editing?x:v)}
  $('tradeForm').onsubmit=async e=>{
    e.preventDefault();
    let t;
    if(!$('sale').hidden){
      t={...editing,fills:[...(editing.fills||[])]};
      const day=$('sellDay').value,price=value('soldPrice'),qty=value('soldQty');
      if(fillIndex>=0)t.fills[fillIndex]={day,price,qty};
      else if(qty===t.shares-X.sold(t))t.sale={day,price};
      else t.fills.push({day,price,qty});
      t.fills.sort((a,b)=>a.day.localeCompare(b.day));
    }else{
      t={...editing,code:$('code').value.trim().toUpperCase(),name:$('name').value.trim(),cost:value('cost'),shares:value('shares'),
        line:value('line'),bought:$('bought').value,model:$('model').value,atOpen:$('atOpen').checked};
      if(sourceM&&sourceM.code===t.code&&X.isM(t)){
        if(X.ymd(t.bought)<sourceM.entry){text('tradeNote','해당 M 후보의 진입 예정일은 '+fmt(sourceM.entry)+'입니다. 이전 매수는 내 매매에서 별도로 등록하세요.');return}
        t.mSignal=sourceM;
      }
      if(t.mSignal&&(t.mSignal.code!==t.code||!X.isM(t)||X.ymd(t.bought)<t.mSignal.entry))delete t.mSignal;
      if(editing&&t.code!==editing.code)delete t.bars;
      if(editing&&t.model!==X.plan(editing)&&!confirm('기존 체결은 유지하고 매수일부터 새 전략으로 다시 계산할까요?'))return;
    }
    if(!validTrade(t)){text('tradeNote','날짜·단가·잔량을 확인하세요. 누적 매도는 매수 수량 이내, 손절선은 매수가 미만이어야 합니다.');return}
    if(!editing&&!data.stocks[t.code]&&!confirm('현재 시세가 없는 종목입니다. 코드를 확인하셨나요?'))return;
    $('saveTrade').disabled=true;
    try{await store(editing?replaceOld(t):[t,...trades])}catch(_){text('tradeNote',saveError)}
    finally{$('saveTrade').disabled=false}
  };
  $('delete').onclick=async()=>{
    if(!confirm($('sale').hidden?'매수와 모든 매도 체결을 삭제할까요?':'이 체결을 취소하고 잔량을 다시 계산할까요?'))return;
    let next;
    if($('sale').hidden)next=trades.filter(t=>t!==editing);
    else{
      const t={...editing};
      if(fillIndex>=0)t.fills=t.fills.filter((_,i)=>i!==fillIndex);
      else delete t.sale;
      next=replaceOld(t);
    }
    try{await store(next)}catch(_){text('tradeNote',saveError)}
  };
  $('export').onclick=()=>{
    if(!trades.length||!confirm('매매 내역이 암호화되지 않은 파일로 저장됩니다. 다운로드할까요?'))return;
    const url=URL.createObjectURL(new Blob([JSON.stringify({version:2,demo,trades})],{type:'application/json'}));
    const a=el('a');a.href=url;a.download='EngiStock-'+today()+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
  };
  $('import').onclick=()=>$('backup').click();
  $('backup').onchange=async e=>{
    const f=e.target.files[0];e.target.value='';if(!f)return;
    try{
      if(f.size>30000000)throw Error();
      const obj=JSON.parse(await f.text());
      if(obj.demo!==demo||![1,2].includes(obj.version)||!Array.isArray(obj.trades)||!obj.trades.length||!obj.trades.every(validTrade))throw Error();
      if(obj.version===1)obj.trades=obj.trades.map(t=>({code:t.code,name:t.name,cost:t.cost,shares:t.shares,line:t.line,bought:t.bought,sale:t.sale}));
      if(confirm('현재 기록 전체를 백업 '+obj.trades.length+'건으로 교체할까요?'))await store(obj.trades);
    }catch(_){alert('복원하지 못했습니다. 백업 파일과 저장 권한을 확인하세요.')}
  };
  async function unlock(k,save=false){
    const plain=await decrypt(k,packet);
    if(demo)return;
    key=k;
    if(save)try{await localKey('set',k)}catch(_){note('자동 열기를 저장하지 못했습니다.')}
    try{await loadTrades()}catch(_){failed=true;note('기기에 저장한 매매 내역을 읽지 못했습니다.')}
    if(!demo)display(plain);
  }
  async function refresh(){
    if(busy||demo)return;
    busy=true;$('refresh').disabled=true;
    try{
      const next=await readFeed();
      if(demo)return;
      const changed=next.packet!==packet?.packet;
      failedChart=null;
      if(changed)chartCache=null;
      packet=next;last=Date.now();good=true;note('');
      text('publicDate','최근 종가 · '+fmt(next.date));
      if(key&&!data){try{await unlock(key)}catch(_){key=null;note('저장된 키를 확인하고 다시 열어 주세요.')}}
      else if(key&&(changed||data.date!==next.date))display(await decrypt(key,next));
      else if(data){status();book();fetchPaper();fetchStats()}
    }catch(_){
      if(demo)return;
      good=false;note('최신 자료를 확인하지 못했습니다. 잠시 후 새로고침하세요.');
      if(data){status();book()}else text('publicDate','연결 확인 필요');
    }finally{busy=false;$('refresh').disabled=false}
  }
  $('refresh').onclick=refresh;
  $('choose').onclick=()=>$('keyFile').click();
  $('keyFile').onchange=async e=>{
    const f=e.target.files[0];e.target.value='';if(!f)return;
    try{
      if(!packet)await refresh();
      if(!packet||f.size<1000||f.size>4096)throw Error();
      const k=await crypto.subtle.importKey('pkcs8',await f.arrayBuffer(),algo,false,['unwrapKey']);
      note('');await unlock(k,$('saveKey').checked);
    }catch(_){note('키 파일과 네트워크를 확인하세요. 최신 Chrome 또는 Safari가 필요합니다.')}
  };
  $('exit').onclick=async()=>{
    if(!demo){
      if(!confirm('이 브라우저에서 TOP 10과 장전 점검의 자동 열기를 해제할까요? 매매 기록은 남습니다.'))return;
      try{await localKey('remove');localStorage.removeItem(HOME);localStorage.setItem('engistock.swing.lock',String(Date.now()))}catch(_){note('설정에서 사이트 데이터를 확인하세요.');return}
    }
    pattern?.clear();
    sector?.clear();
    location.reload();
  };
  $('tryWait').onclick=()=>{
    if(!demo)return;
    const d=data.latest;
    d.allow=!d.allow;
    d.above=d.allow?390:91;
    data.breadth[data.breadth.length-2]=(d.allow?402:136)/d.total*100;
    data.breadth[data.breadth.length-1]=d.above/d.total*100;
    text('tryWait',d.allow?'관망 예시 보기':'매수 검토 예시 보기');
    display(data);
  };
  $('example').onclick=()=>{if(key||data)return;demo=true;key=null;note('');trades=[];$('refresh').hidden=true;display(preview())};
  window.addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
  window.addEventListener('storage',e=>{if(((e.key===HOME&&!e.newValue)||e.key==='engistock.swing.lock')&&key)location.reload()});
  async function init(){
    try{key=await localKey('get')}catch(_){}
    await refresh();
    setInterval(()=>{if(!document.hidden&&!demo){status();if(Date.now()-last>=180000)refresh()}},15000);
    document.addEventListener('visibilitychange',()=>{if(!document.hidden&&!demo){status();refresh()}});
  }
  let comparison=null;
  try{
    comparison=window.EngiCompare?.({go:showTab,open:(s,order)=>{select(s);openChart(s,null,false,order)}})||null;
  }catch{
    // Comparison is an optional, read-only view. Never block the core dashboard.
    $('compareTab').hidden=true;$('publicLab').hidden=true;
  }
  init();
})();
