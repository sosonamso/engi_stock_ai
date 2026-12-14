(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const ROOT = 'sosonamso/engi_stock_ai';
  const FEED = 'b-latest.json';
  const HOME = 'engi.b.home.v1';
  const schema = 'engistock.b.1', v2='engistock.b.2';
  const terms=[1,3,5,10,20];
  let movement='all';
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
  let currentKey, packet, report, selected, saved = false, busy = false, selectedMarket = 'ALL';
  let generation = 0, lastFetch = 0, lastGood = false;
  const algo = {name:'RSA-OAEP',hash:'SHA-256'};

  // A non-exportable browser key is kept only after a successful trial decryption.
  function localKey(task, value) {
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
          op = task === 'set' ? kv.put(value, ROOT) : task === 'remove' ? kv.delete(ROOT) : kv.get(ROOT);
        } catch (err) { db.close(); reject(err); return; }
        tx.oncomplete = () => { db.close(); resolve(op.result); };
        tx.onabort = tx.onerror = () => { db.close(); reject(new Error('storage unavailable')); };
      };
    });
  }
  function validate(data, date, version) {
    const tracked=version===v2, length=tracked?60:6;
    if (data.version !== version || !Number.isFinite(Date.parse(data.generated)) ||
        !Array.isArray(data.days) || data.days.length !== length || data.days.at(-1).date !== date) throw Error();
    for (const [i,d] of data.days.entries()) {
      if (![d.date, d.entry].every(s=>/^20\d{6}$/.test(s)) || d.entry <= d.date ||
          (i && data.days[i-1].entry !== d.date) ||
          !Number.isInteger(d.above) || !Number.isInteger(d.total) || d.total<100 ||
          d.above<0 || d.above>d.total || d.allow !== (2*d.above >= d.total) ||
          !Array.isArray(d.stocks) || d.stocks.length!==10) throw Error();
      if (new Set(d.stocks.map(x=>x.code)).size !== 10) throw Error();
      if(tracked && typeof d.timely!=='boolean')throw Error('mode');
      for (const s of d.stocks) {
        if(tracked) {
          const age=length-1-i;
          const prev=i?data.days[i-1].stocks.findIndex(x=>x.market===s.market&&x.code===s.code)+1:null;
          if(!Number.isInteger(s.previous)||s.previous<0||s.previous>10||(i&&prev!==s.previous)||
             (s.opening!==null&&(!Number.isInteger(s.opening)||s.opening<=0))||
             !Array.isArray(s.returns)||s.returns.length!==terms.length||
             s.returns.some((v,j)=>terms[j]>age?v!==null:v!=='missing'&&(!Number.isFinite(v)||v<=-1))||
             ((s.opening===null)!==(!Number.isFinite(s.returns[0])))) throw Error('tracking');
        }
        if (!/^[0-9A-Z]{6}$/.test(s.code) || !['KOSPI','KOSDAQ'].includes(s.market) ||
            typeof s.name!=='string' || !s.name || !Number.isInteger(s.close) || s.close<=0 ||
            ![s.change,s.week,s.month,s.stop].every(Number.isFinite) || s.stop<.04 || s.stop>.12) throw Error();
      }
    }
    return data;
  }
  async function decrypt(key, item) {
    const buf = Uint8Array.from(atob(item.packet), c=>c.charCodeAt(0));
    const tracked=item.version===v2;
    if (buf.length !== (tracked?262556:24988) || (!tracked&&item.version!==schema)) throw Error('feed');
    const aes = await crypto.subtle.unwrapKey('raw',buf.subarray(0,384),key,
       {name:'RSA-OAEP'},{name:'AES-GCM'},false,['decrypt']);
    const clear = await crypto.subtle.decrypt({name:'AES-GCM',iv:buf.subarray(384,396),
      additionalData:new TextEncoder().encode(tracked?'EngiStock/KR/B/2':'EngiStock/KR/B/1')},aes,buf.subarray(396));
    return validate(JSON.parse(new TextDecoder().decode(clear)),item.date,item.version);
  }
  async function readFeed() {
    // GITHUB_TOKEN commits do not trigger a Pages rebuild. Use the live branch.
    const urls = ['https://raw.githubusercontent.com/'+ROOT+'/main/'+FEED+'?t='+Date.now(),
      'https://api.github.com/repos/'+ROOT+'/contents/'+FEED+'?ref=main'];
    for (const [idx,url] of urls.entries()) {
      const abort = new AbortController();
      const timeout = setTimeout(()=>abort.abort(),8500);
      try {
        const res = await fetch(url,{cache:'no-store',credentials:'omit',referrerPolicy:'no-referrer',
          signal:abort.signal,headers:idx ? {Accept:'application/vnd.github.raw+json'} : {}});
        if (!res.ok) continue;
        let data = await res.json();
        if (data.encoding==='base64') data=JSON.parse(atob(data.content));
        if ((data.version===schema||data.version===v2) && /^20\d{6}$/.test(data.date) && typeof data.packet==='string' &&
            data.packet.length<351000 && (!packet || (data.date>=packet.date && data.version>=packet.version))) return data;
      } catch (_) { /* fall back to the other read-only endpoint */ }
      finally { clearTimeout(timeout); }
    }
    throw Error('download');
  }
  function gate() {
    $('board').hidden=true;
    for(const id of ['rows','journal','measures','movers','departed','day']) $(id).replaceChildren();
    $('gate').hidden=false;
    $('forget').hidden=!saved;
    $('publicDate').textContent=packet ? '최근 자료  ·  '+packet.date.slice(0,4)+'.'+label(packet.date) : '';
  }
  function element(tag, cls, text) {
    const el=document.createElement(tag);
    if (cls) el.className=cls;
    if (text!==undefined) el.textContent=text;
    return el;
  }
  function icon(name) {
    const ns='http://www.w3.org/2000/svg';
    const svg=document.createElementNS(ns,'svg'),use=document.createElementNS(ns,'use');
    use.setAttribute('href','#'+name);
    svg.setAttribute('aria-hidden','true');
    svg.append(use);
    return svg;
  }
  const moveType = (s,i) => !s.previous ? 'new' : s.previous>i+1 ? 'rise' : s.previous<i+1 ? 'fall' : 'same';
  const moveLabels = {all:'전체',new:'신규',rise:'상승',same:'유지',fall:'하락'};
  function badge(s,i) {
    const type=moveType(s,i);
    const delta=Math.abs(s.previous-i-1);
    const text=type==='new'?'신규':type==='same'?'유지':(type==='rise'?'▲':'▼')+delta;
    const tag=element('span','badge '+type,text);
    tag.title=type==='new'?'직전 거래일 TOP 10 미포함':'전일 '+s.previous+'위 → '+(i+1)+'위';
    tag.setAttribute('aria-label',tag.title);
    return tag;
  }
  function changes() {
    const on=report.version===v2;
    $('changes').hidden=!on;
    if (!on) return;
    const idx=report.days.indexOf(selected), prev=report.days[idx-1];
    $('moveTitle').textContent=(prev?label(prev.date):'직전 거래일')+' 대비  ·  '+(selected.timely?'장전 산출':'과거 재산출');
    const items=selected.stocks.map(moveType);
    $('movers').replaceChildren();
    for(const [key,title] of Object.entries(moveLabels)){
      const n=key==='all'?10:items.filter(m=>m===key).length;
      const btn=element('button',key,title+' '+n);
      btn.dataset.move=key;
      btn.setAttribute('aria-pressed',String(movement===key));
      btn.addEventListener('click',()=>{
        movement=key;
        for(const el of $('movers').children) el.setAttribute('aria-pressed',String(el===btn));
        renderRows();
      });
      $('movers').append(btn);
    }
    const gone=prev?.stocks.filter((s,i)=>!selected.stocks.some(x=>x.previous===i+1))||[];
    $('departed').textContent=gone.length?'이탈  '+gone.map(s=>s.name).join(' · '):'';
  }
  function pctCell(value, cls='', unit=true) {
    return Number.isFinite(value) ? element('span',cls+' '+sign(value),change(value).replace('%',unit?'%':'')) :
      element('span',cls+' dim',value==='missing'?'결측':'대기');
  }
  function lineOfReturns(first,values,cls) {
    const line=element('div','termLine '+cls);
    line.append(first,...values.map(v=>pctCell(v,'',false)));
    return line;
  }
  function marks(s) {
    const box=element('div','marks');
    const title=element('div','markTitle',s.opening?'진입 시가 '+won(s.opening)+'원':
      s.returns[0]===null?'진입 시가 대기':'진입 시세 결측');
    title.append(element('span',null,s.previous?'직전 '+s.previous+'위':'직전 TOP 10 밖'));
    box.append(title);
    const strip=element('div','strip');
    s.returns.forEach((v,i)=>{
      const cell=element('div');
      cell.append(element('small',null,terms[i]+'일 후'),pctCell(v));
      strip.append(cell);
    });
    box.append(strip);
    return box;
  }
  function summary(values) {
    const valid=values.filter(Number.isFinite).sort((a,b)=>a-b);
    const n=valid.length;
    const median=n?(valid[Math.floor((n-1)/2)]+valid[Math.floor(n/2)])/2:null;
    return {n, median, due:values.filter(v=>v!==null).length,
      mean:n?valid.reduce((a,v)=>a+v,0)/n:null,
      rate:n?100*valid.filter(v=>v>0).length/n:null};
  }
  function renderPerformance() {
    const days=report.days;
    const when=$('when').value, which=$('which').value;
    const period=$('matched').checked ? days.slice(0,-20) : days;
    const daysShown=period.filter(d=>when==='all'||(when==='pass'?d.allow:when==='live'?d.timely:!d.timely));
    const groups=daysShown.map(day=>({day,rows:day.stocks.map((s,i)=>({s,i})).filter(({s,i})=>
      which==='all'||which===moveType(s,i))})).filter(g=>g.rows.length);
    const records=groups.flatMap(g=>g.rows);
    const count=groups.filter(g=>g.day.timely).length;
    $('range').textContent=label(period[0].date)+' – '+label(period.at(-1).date)+'  ·  '+period.length+'거래일 중 '+groups.length+'일'+
      '  ·  장전 산출 '+count+'일 / 과거 재산출 '+(groups.length-count)+'일';
    const measures=$('measures'),journal=$('journal');
    measures.replaceChildren();journal.replaceChildren();
    if (!records.length) {
      measures.append(element('p','empty',when==='live'?'선택한 조건의 장전 산출 기록이 아직 없습니다.':'선택한 조건을 만족하는 종목이 없습니다.'));
      return;
    }
    for(const [i,t] of terms.entries()){
      const stat=summary(records.map(({s})=>s.returns[i]));
      const line=element('div','sumLine');
      const hit=element('span','hit',stat.n?stat.rate.toFixed(1)+'%':'—');
      if(stat.n){
        const bar=element('progress');
        bar.max=100;bar.value=stat.rate;bar.setAttribute('aria-label',t+'일 상승 비율');
        hit.append(bar);
      }
      line.append(element('span',null,t+'일'),stat.n?pctCell(stat.mean,'avg'):element('span','dim',stat.due?'결측':'대기'),
        stat.n?pctCell(stat.median,'median'):element('span','dim','—'),
        hit,element('span','num',stat.n+' / '+stat.due));
      measures.append(line);
    }
    const head=element('div','termLine colHead');
    for(const label of ['선정일',...terms.map(n=>n+'일')]) head.append(element('span',null,label));
    journal.append(head);
    for(const {day,rows} of groups.reverse()) {
      const entry=element('details','journalEntry');
      entry.dataset.date=day.date;
      const heading=element('summary');
      const stats=terms.map((t,i)=>summary(rows.map(({s})=>s.returns[i])));
      const stamp=element('span','session',short(day.date));
      stamp.append(icon('chevron'));
      heading.append(lineOfReturns(stamp,stats.map(x=>x.n?x.mean:x.due?'missing':null),''));
      entry.append(heading);
      entry.addEventListener('toggle',()=>{
        if(!entry.open||entry.childElementCount>1)return;
        const box=element('div','journalDetail');
        const info=element('p','dayInfo',label(day.date)+' 선정 · '+label(day.entry)+' 시가 진입 가정');
        info.append(element('small',null,(day.timely?'장전 산출':'과거 재산출')+' · 시장 조건 '+(day.allow?'충족':'미달')+' · '+rows.length+'종목'));
        box.append(info);
        const dates=element('div','termLine settle');
        dates.append(element('span',null,'평가일'));
        const offset=days.indexOf(day);
        for (const t of terms) dates.append(element('span',null,days[offset+t]?short(days[offset+t].date):'—'));
        box.append(dates);
        for (const {s,i} of rows){
          const top=element('div','ticker');
          top.append(element('strong',null,(i+1)+'위  '+s.name),badge(s,i),
            element('span','dim',s.opening?won(s.opening)+'원':s.returns[0]===null?'시가 대기':'시가 결측'));
          box.append(top,lineOfReturns(element('span','dim','수익률'),s.returns,'byStock'));
        }
        const back=element('button','backDay','이날 순위 보기');
        back.addEventListener('click',()=>{
          $('day').value=day.date;
          $('day').dispatchEvent(new Event('change'));
          switchView(false);
          $('views').scrollIntoView({block:'start'});
        });
        box.append(back);
        entry.append(box);
      });
      journal.append(entry);
    }
  }
  function switchView(perf) {
    $('rankView').hidden=perf;
    $('picker').hidden=perf;
    $('perfView').hidden=!perf;
    $('rankTab').setAttribute('aria-pressed',String(!perf));
    $('perfTab').setAttribute('aria-pressed',String(perf));
    if(perf)renderPerformance();
  }
  $('rankTab').addEventListener('click',()=>switchView(false));
  $('perfTab').addEventListener('click',()=>switchView(true));
  for(const id of ['when','which','matched']) $(id).addEventListener('change',renderPerformance);
  function detail(s) {
    const body=element('div','details');
    const quick=element('div','quick');
    const chart=element('a',null,'네이버 증권');
    chart.href='https://stock.naver.com/domestic/stock/'+s.code+'/price';
    chart.target='_blank';chart.rel='noopener noreferrer';chart.append(icon('upRight'));
    quick.append(element('span',null,'5일 '+change(s.week)+'  ·  20일 '+change(s.month)),chart);
    const box=element('div','calc');
    const lab=element('label',null,'예상 진입가 (원)');
    const input=element('input');
    input.type='text';input.inputMode='numeric';input.autocomplete='off';input.maxLength=12;
    input.value=String(s.close);
    lab.append(input);
    const floor=element('b'), target=element('b');
    box.append(lab);
    for (const [title,n] of [['손절선',floor],['익절가 +15%',target]]) {
      const div=element('div');div.append(element('span',null,title),n);box.append(div);
    }
    const helper=element('p');
    function recalc() {
      const text=input.value.replace(/,/g,'').trim();
      const valid=/^[0-9]{1,9}$/.test(text) && Number(text)>0;
      const price=Number(text);
      floor.textContent=valid ? won(price*(1-s.stop))+'원' : '—';
      target.textContent=valid ? won(price*1.15)+'원' : '—';
      const tooHigh=valid && price*100>s.close*128;
      helper.className=tooHigh||!valid?'gapWarn':'';
      helper.textContent=!valid?'진입가를 원 단위로 입력하세요.':tooHigh?
        '전일 종가보다 28% 초과 상승한 시가에서는 매수를 제외합니다.':
        '기본값은 기준일 종가입니다. 실제 매수가를 입력하면 다시 계산합니다. 원 단위 반올림, 호가 단위와 거래비용 적용 전입니다.';
    }
    input.addEventListener('input',recalc);recalc();
    if(s.returns)body.append(marks(s));
    body.append(quick,box,helper);
    return body;
  }
  function renderRows() {
    const list=$('rows');list.replaceChildren();
    selected.stocks.forEach((s,i)=>{
      if (selectedMarket!=='ALL' && selectedMarket!==s.market) return;
      if (movement!=='all' && moveType(s,i)!==movement) return;
      const outer=element('div','quote'),btn=element('button','grid line');
      btn.setAttribute('aria-expanded','false');
      const stock=element('span','stock',s.name);
      if(s.returns)stock.append(badge(s,i));
      stock.append(element('small',null,(s.market==='KOSPI'?'코스피':'코스닥')+' · '+s.code));
      const price=element('span','price',won(s.close)+'원');
      price.append(element('small',sign(s.change),change(s.change)));
      btn.append(element('span',i<3?'place medal':'place',i+1),stock,price,
        element('span','extra '+sign(s.week),change(s.week)),
        element('span','extra '+sign(s.month),change(s.month)),
        element('span',null,'−'+(s.stop*100).toFixed(1)+'%'),icon('chevron'));
      btn.addEventListener('click',()=>{
        const next=outer.classList.toggle('opened');
        btn.setAttribute('aria-expanded',String(next));
        if (!outer.lastElementChild.classList.contains('details')) outer.append(detail(s));
        outer.lastElementChild.hidden=!next;
      });
      outer.append(btn);list.append(outer);
    });
    if (!list.childElementCount) list.append(element('p','empty','선택한 조건을 만족하는 종목이 없습니다.'));
  }
  function renderStatus() {
    if (!selected || !report) return;
    const d=selected;
    const now=stamp(Date.now()),today=now.slice(0,8),time=now.slice(8);
    const prior=d!==report.days.at(-1), late=now>=d.entry+'0900';
    const wait=late && (today>d.entry || time>='1530');
    const active=lastGood && selected.timely!==false && !prior && !late && now>=d.date+'1530';
    const caption=d.allow?'조건 충족':'조건 미달';
    $('status').className='status'+(active?(d.allow?'':' wait'):wait&&!prior?' wait':' past');
    $('entry').textContent=label(d.entry)+' 시가 기준';
    $('pill').textContent=!lastGood?'갱신 확인 필요':prior?'과거 결과':active?(d.allow?'매수 검토':'매수 보류'):wait?'새 자료 대기':'시가 지남';
    $('headline').textContent=active?(d.allow?'상위 10종목을 확인하세요':'신규 매수는 쉽니다'):
      prior?'지난 순위 · '+caption:!lastGood?'연결을 다시 확인하세요':wait?'다음 순위를 기다리고 있습니다':'시가 진입 시간이 지났습니다';
    $('explain').textContent=active?(d.allow?'시가 갭과 실제 매수 가능 여부를 확인하세요.':'20일선 위 종목이 절반 미만입니다. 순위는 참고용입니다.'):
      label(d.date)+' 종가 기준 '+caption+'입니다. 지난 신호로 새로 진입하지 않습니다.';
    $('listTitle').textContent=active?(d.allow?'매수 후보':'관심 순위'):'지난 순위';
    $('percent').textContent=(100*d.above/d.total).toFixed(2)+'%';
    $('progress').value=d.above/d.total;
    $('ratio').textContent=won(d.above)+' / '+won(d.total)+'종목';
  }
  function resetMarket() {
    selectedMarket='ALL';
    document.querySelectorAll('[data-market]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.market==='ALL')));
  }
  function display(data) {
    report=data;selected=data.days.at(-1);movement='all';
    $('views').hidden=data.version!==v2;
    switchView(data.version===v2 && !$('perfView').hidden);
    resetMarket();
    $('gate').hidden=true;$('board').hidden=false;$('forget').hidden=false;
    $('day').replaceChildren();
    for (const item of data.days.slice().reverse()) {
      const option=element('option',null,label(item.date)+(item===selected?' · 최신':''));
      option.value=item.date;$('day').append(option);
    }
    $('stamp').textContent='결과 생성  '+kst(Date.parse(data.generated)).slice(0,16).replace('T',' ')+' KST   ·   최근 '+data.days.length+'거래일';
    movement='all';changes();renderStatus();renderRows();
  }
  async function refresh() {
    if (busy) return;
    busy=true;$('refreshBtn').disabled=true;
    const rev=generation;
    try {
      const next=await readFeed();
      if (rev!==generation) return;
      const changed=!packet || packet.packet!==next.packet;
      packet=next;lastGood=true;
      if (!currentKey) {gate();note('');return;}
      if (changed || !report) {
        let clear;
        try { clear=await decrypt(currentKey,packet); }
        catch (_) {
          currentKey=null;selected=null;report=null;gate();
          note('기기에 맞는 새 키 파일을 선택하세요.');return;
        }
        if (rev!==generation) return;
        display(clear);
      } else renderStatus();
      note('');
    } catch (_) {
      if (rev!==generation) return;
      lastGood=false;
      if (!report) gate(); else renderStatus();
      note('최신 결과를 확인하지 못했습니다. 잠시 후 위의 새로고침 버튼을 누르세요.');
    } finally {
      busy=false;lastFetch=Date.now();$('refreshBtn').disabled=false;
    }
  }
  $('choose').addEventListener('click',()=> $('keyFile').click());
  $('keyFile').addEventListener('change',async e=>{
    const file=e.target.files[0]; e.target.value='';
    if (!file) return;
    $('choose').disabled=true;
    const rev=++generation;
    try {
      if (!packet) {
        try { packet=await readFeed(); lastGood=true; }
        catch (_) { note('결과를 불러오지 못했습니다. 연결을 확인한 후 다시 시도하세요.');return; }
      }
      if (file.size<1000 || file.size>4096) throw Error();
      const key=await crypto.subtle.importKey('pkcs8',await file.arrayBuffer(),algo,false,['unwrapKey']);
      const clear=await decrypt(key,packet);
      if (generation!==rev) return;
      currentKey=key;note('');
      if ($('saveKey').checked) {
        try {
          await localKey('set',key);saved=true;
          localStorage.setItem(HOME,'yes');
        } catch (_) {note('브라우저 저장이 제한되어 이번 화면에서만 열립니다.');}
      } else {
        try {await localKey('remove');localStorage.removeItem(HOME);saved=false;} catch (_) {}
      }
      if (generation===rev) display(clear);
    } catch (_) {
      note('키를 확인할 수 없습니다. 처음 받은 EngiStock-B.engikey 파일을 선택하세요.');
    } finally {$('choose').disabled=false;}
  });
  $('forget').addEventListener('click',async()=>{
    if (!confirm('이 브라우저의 자동 열기를 해제할까요? 다시 열려면 키 파일이 필요합니다.')) return;
    generation++;
    try {
      if (saved) await localKey('remove');
      try {localStorage.removeItem(HOME);} catch (_) {}
      location.reload();
    } catch (_) {note('저장된 키를 지우지 못했습니다. 이 사이트의 브라우저 데이터를 삭제하세요.');}
  });
  $('day').addEventListener('change',()=>{
    selected=report.days.find(d=>d.date===$('day').value);
    resetMarket();
    movement='all';changes();renderStatus();renderRows();
  });
  document.querySelectorAll('[data-market]').forEach(b=>b.addEventListener('click',()=>{
    selectedMarket=b.dataset.market;
    document.querySelectorAll('[data-market]').forEach(x=>x.setAttribute('aria-pressed',String(b===x)));
    renderRows();
  }));
  $('refreshBtn').addEventListener('click',refresh);
  window.addEventListener('storage',e=>{
    if ((e.key===HOME||e.key===null)&&!e.newValue&&saved) location.reload();
  });
  window.addEventListener('pageshow',e=>{if(e.persisted) location.reload();});
  function tick() {
    if (document.hidden) return;
    renderStatus();
    if (Date.now()-lastFetch>=180000) refresh();
  }
  async function start() {
    if (!window.isSecureContext || !window.crypto?.subtle) {
      note('기기 보안을 위해 HTTPS 주소를 Chrome 또는 Safari에서 열어 주세요.');return;
    }
    try {currentKey=await localKey('get');saved=!!currentKey;} catch (_) {}
    await refresh();
    setInterval(tick,15000);
    document.addEventListener('visibilitychange',tick);
  }
  start();
})();
