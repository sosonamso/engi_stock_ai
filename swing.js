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
          if(['engistock.forward.1','engistock.forward.2'].includes(data.version)&&data.date===packet.date&&typeof data.packet==='string'&&data.packet.length<351000)return data;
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
    if(!d||demo||paper?.comparison||loadingFor===d)return;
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
      paper=result;
    }catch{
      if(data===d)text('paperState','기준일이 일치하는 모의 기록 대기 · 자동 재확인');
    }finally{
      if(loadingFor===d)loadingFor=null;
    }
    if(data===d&&paper){renderLedger();list();status()}
  }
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
      msg=['관망','오늘은 신규 매수를 쉽니다',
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
    data=d;paper=demo?demoPaper(d):null;
    comparison?.swap(demo);
    if(initial)showTab(comparison&&['#compare','#paper','#research'].includes(location.hash)?'compare':'picks',false);
    text('paperBadge','');text('paperState','모의 기록 확인 중…');
    $('paperPicks').replaceChildren();$('paperLog').replaceChildren();
    if(paper)renderLedger();else fetchPaper();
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
  function showTab(name,link=true){
    for(const t of tabs){
      $(t+'View').hidden=t!==name;$(t+'Tab').setAttribute('aria-pressed',t===name);
    }
    $('pulse').hidden=name!=='picks';
    $('comparePeek').hidden=!comparison||name!=='picks';
    if(link)history.replaceState(null,'',location.pathname+location.search+
      (name==='compare'?comparison.address():''));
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
    const group=comparisonOrder||(shadow==='vcp'?paper.next.vcp:shadow?paper.next.watch:held?trades.filter(t=>!t.sale):data.latest.stocks.filter(visiblePick));
    const at=group.indexOf(s);
    $('pager').hidden=group.length<2||at<0;
    text('chartPosition',(comparisonOrder?'비교':shadow==='vcp'?'VCP':shadow?'반등':held?'보유':'후보')+' '+(at+1)+' / '+group.length+' · 좌우로 밀기');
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
    const levels=!shadow&&cost>0&&cost<1e9?[cost,trade?trade.line:Math.floor(cost*(1-s.stop)+1e-7),Math.ceil(cost*115/100)]:[];
    const ticket=window.candles.begin(s,fmt(d.date),demo,!!held||shadow);
    $('chartLinks').replaceChildren(stockLinks(code));
    try{
      let chart;
      if(demo){
        const pick=d.latest.stocks.find(item=>item.code===code);
        if(!pick)throw Error();
        chart=window.candles.sample(pick,d.stocks[code][1][1][0]);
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
      window.candles.show(ticket,chart,levels,!!trade);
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
  const vaultID=ROOT+'.trades.v1';
  let version=0,editing=null;
  function validTrade(t){
    const day=x=>/^\d{4}-\d{2}-\d{2}$/.test(x)&&x<=today()&&new Date(x).toISOString().slice(0,10)===x;
    const amount=n=>Number.isSafeInteger(n)&&n>0&&n<1e9;
    return /^[A-Z0-9]{6}$/.test(t.code)&&typeof t.name==='string'&&t.name.trim()&&t.name.length<=36&&day(t.bought)&&
      amount(t.cost)&&amount(t.shares)&&t.shares<=9999999&&amount(t.line)&&t.line<t.cost&&
      (!t.sale||amount(t.sale.price)&&day(t.sale.day)&&t.sale.day>=t.bought);
  }
  async function loadTrades(){
    if(demo)return;
    const box=await localKey('get',null,vaultID);
    version=box?.version||0;
    if(!box){trades=[];return}
    const clear=await crypto.subtle.decrypt({name:'AES-GCM',iv:box.iv},box.key,box.cipher);
    trades=JSON.parse(new TextDecoder().decode(clear));
  }
  async function store(next){
    if(!next.every(validTrade))throw Error('invalid');
    if(!demo){
      if(failed)throw Error();
      const save=async()=>{
        const old=await localKey('get',null,vaultID);
        if((old?.version||0)!==version)throw Error('conflict');
        const k=old?.key||await crypto.subtle.generateKey({name:'AES-GCM',length:256},false,['encrypt','decrypt']);
        const iv=crypto.getRandomValues(new Uint8Array(12));
        const cipher=await crypto.subtle.encrypt({name:'AES-GCM',iv},k,new TextEncoder().encode(JSON.stringify(next)));
        await localKey('set',{key:k,iv,cipher,version:version+1},vaultID);
        version++;
      };
      if(navigator.locks)await navigator.locks.request(vaultID,save);else await save();
    }
    trades=next;book();list();$('held').checked=trades.some(t=>t.code===selected.code&&!t.sale);calculate();
    showTab('book');$('trade').close();
  }
  function book(){
    const open=trades.filter(t=>!t.sale);
    text('bookCount',open.length);
    $('holdings').replaceChildren();$('sold').replaceChildren();
    if(!open.length)$('holdings').append(el('p',failed?'저장소를 열 수 없습니다. 브라우저 설정을 확인하세요.':'매수 내역을 등록하면 TOP 10에서 빠져도 여기서 추적합니다.','empty'));
    if(open.length===trades.length)$('sold').append(el('p','청산한 매매가 없습니다.','empty'));
    let attention=0;
    for(const t of trades){
      const pos=el('article','','position');
      pos.append(el('strong',t.name+' · '+t.code),el('p',t.bought+' 매수 · '+money(t.cost)+' × '+won(t.shares)+'주'));
      if(t.sale){
        pos.append(row(t.sale.day+' 전량 매도 · '+money(t.sale.price),money((t.sale.price-t.cost)*t.shares)+' (비용 전)'));
      }else{
        pos.append(action('일봉 · 수급 · 점수 보기 ↗',()=>openChart(t,t)),stockLinks(t.code));
        const quote=data.stocks[t.code],buy=t.bought.replaceAll('-',''),dates=data.dates;
        const state=el('b','','low'),idx=dates.indexOf(buy),age=idx<0?0:dates.length-idx;
        let reason='';
        if(!good&&!demo)reason='갱신 실패 · 증권사에서 확인';
        else if(buy>data.date)reason='매수일 종가 대기';
        else if(!quote)reason='시세 없음 · 거래정지 및 코드 확인';
        else{
          const [close,a,prev,history]=quote;
          const pnl=(close/t.cost-1)*100;
          const prior=a?.[1]&&prev?.[1]?a[1][0]-prev[1][0]:null;
          const gap=prior===null?'':prior===0?' · 전일 동일':' · 전일 대비 '+(prior>0?'+':'')+prior+'점';
          if(!age||history.length<age)reason=idx<0&&buy<dates[0]?'20거래일 경과 · 청산 여부 확인':'시세 연속성 또는 매수일 확인 필요';
          else{
            const hit=history.slice(0,age).reverse().findIndex(c=>c<=t.line);
            if(hit>=0)reason=fmt(dates[idx+hit])+' 손절선 이하 마감 · 다음 시가 매도 규칙 확인';
            else if(close*100>=t.cost*115)reason='종가가 익절 기준 이상 · 체결 확인';
            else if(age>=20)reason='20거래일 보유 기한 도달 · 청산 확인';
            else if(close<=t.line*1.02)reason='손절선과 2% 이내 · 종가 확인';
            else if(!a)reason='점수 산출 대상 이탈 · 종가 확인';
            else if(!a[1])reason='과거 표본 부족 · 종가 확인';
            else if(prior!==null&&prior<=-10)reason='점수 10점 이상 하락 · 조건 재점검';
            else if(a[1][1]<0)reason='유사 신호 평균 음수 · 조건 재점검';
            else{reason='종가 손절 미충족';state.className=''}
          }
          pos.append(row('기준 종가 '+money(close),history.length>=age&&age?pct(pnl)+' · '+money((close-t.cost)*t.shares):'수익률 보류'),
            el('p',a?'현재 '+a[0]+'위 · '+score(a[1])+gap+(a[1]?' · 과거 평균 '+pct(a[1][1]):''):'오늘 B 순위와 점수 없음'));
        }
        if(state.className&&buy<=data.date)attention++;
        state.textContent=reason;
        pos.append(el('p',(age?age+'거래일 · ':'')+'손절선 '+money(t.line)+' · 익절 기준 '+money(Math.ceil(t.cost*115/100))),state,el('br'),action('전량 매도 기록',()=>edit(t,true)));
      }
      pos.append(action('수정',()=>edit(t,!!t.sale)));
      $(t.sale?'sold':'holdings').append(pos);
    }
    $('attention').hidden=!attention;
    text('attention','보유 기록 '+attention+'건 확인 필요 · 손절선과 점수 변화 보기 →');
    $('attention').onclick=()=>showTab('book');
  }
  function edit(t=null,sell=false,s=null){
    editing=t;
    const d=$('trade');
    text('formTitle',sell?'전량 매도 기록':t?'매수 기록 수정':'매수 기록');
    $('tradeForm').reset();
    $('sale').hidden=!sell;$('delete').hidden=!t;
    $('sellDay').required=$('soldPrice').required=sell;
    $('bought').max=$('sellDay').max=today();
    $('bought').value=t?.bought||today();$('sellDay').value=t?.sale?.day||today();
    $('soldPrice').value=t?.sale?.price||'';
    $('code').value=t?.code||s?.code||'';$('name').value=t?.name||s?.name||'';
    $('cost').value=t?.cost||'';$('shares').value=t?.shares||'';$('line').value=t?.line||'';
    text('tradeNote','실제 체결가와 수량을 입력하세요. 손절선은 최초 계획으로 고정합니다. 주문은 실행되지 않습니다.');
    $('cost').oninput=()=>{
      if(!t&&s&&$('code').value===s.code&&!$('line').dataset.manual){
        $('line').value=Math.floor(Number($('cost').value)*(1-s.stop)+1e-7)||'';
        text('tradeNote','선택한 신호의 손절 폭을 적용한 예시입니다. 실제 매수 시 정한 손절선으로 확인하세요.');
      }
    };
    delete $('line').dataset.manual;
    $('line').oninput=()=>{$('line').dataset.manual='1'};
    $('code').oninput=()=>{if(!t){$('line').value='';$('name').value=''}};
    d.showModal();
  }
  $('record').onclick=()=>edit(null,false,selected);
  $('add').onclick=()=>edit();
  $('cancel').onclick=()=>$('trade').close();
  const saveError='기록을 저장하지 못했습니다. 다른 탭의 변경 또는 브라우저 저장 권한을 확인하고 다시 열어 주세요.';
  $('tradeForm').onsubmit=async e=>{
    e.preventDefault();
    const t={code:$('code').value.trim().toUpperCase(),name:$('name').value.trim(),cost:value('cost'),shares:value('shares'),line:value('line'),bought:$('bought').value};
    if(!$('sale').hidden)t.sale={day:$('sellDay').value,price:value('soldPrice')};
    if(!validTrade(t)){text('tradeNote','매수일·매도일과 수량을 확인하고 손절선을 매수가보다 낮게 입력하세요.');return}
    if(!editing&&!data.stocks[t.code]&&!confirm('현재 시세가 없는 종목입니다. 코드를 확인하셨나요?'))return;
    $('saveTrade').disabled=true;
    try{await store(editing?trades.map(x=>x===editing?t:x):[t,...trades])}catch(_){text('tradeNote',saveError)}
    finally{$('saveTrade').disabled=false}
  };
  $('delete').onclick=async()=>{
    if(confirm('이 매매 기록을 삭제할까요?'))try{await store(trades.filter(t=>t!==editing))}catch(_){text('tradeNote',saveError)}
  };
  $('export').onclick=()=>{
    if(!trades.length||!confirm('매매 내역이 암호화되지 않은 파일로 저장됩니다. 다운로드할까요?'))return;
    const url=URL.createObjectURL(new Blob([JSON.stringify({version:1,demo,trades})],{type:'application/json'}));
    const a=el('a');a.href=url;a.download='EngiStock-'+today()+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
  };
  $('import').onclick=()=>$('backup').click();
  $('backup').onchange=async e=>{
    const f=e.target.files[0];e.target.value='';if(!f)return;
    try{
      if(f.size>3000000)throw Error();
      const obj=JSON.parse(await f.text());
      if(obj.demo!==demo||obj.version!==1||!Array.isArray(obj.trades)||!obj.trades.length||!obj.trades.every(validTrade))throw Error();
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
      packet=next;last=Date.now();good=true;note('');
      text('publicDate','최근 종가 · '+fmt(next.date));
      if(key&&!data){try{await unlock(key)}catch(_){key=null;note('저장된 키를 확인하고 다시 열어 주세요.')}}
      else if(key&&(changed||data.date!==next.date))display(await decrypt(key,next));
      else if(data){status();book();fetchPaper()}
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
