(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const legacy = 'engistock.pattern.1', current = 'engistock.pattern.2', size = 524288;
  const url = 'https://raw.githubusercontent.com/sosonamso/engi_stock_ai/main/pattern-latest.json';
  const panel = $('patternView'), note = $('patternNote'), reload = $('patternReload');
  const summary = $('patternSummary'), rows = $('patternRows');
  const dialog = $('patternChart'), canvas = $('patternCanvas');
  if (!panel || !dialog || !canvas) return;
  let session = null, active = null, hover = -1;
  const day = d => typeof d === 'string' && /^20\d{6}$/.test(d) &&
    !isNaN(Date.parse(iso(d))) && new Date(iso(d)).toISOString().startsWith(iso(d));
  const iso = d => d.slice(0,4)+'-'+d.slice(4,6)+'-'+d.slice(6);
  const date = d => day(d) ? iso(d).replaceAll('-','.') : '—';
  const count = n => Number.isSafeInteger(n) && n >= 0;
  const positive = n => Number.isFinite(n) && n > 0;
  const fmt = n => Number.isFinite(n) ? Math.round(n).toLocaleString('ko-KR') : '—';
  const won = n => positive(n) ? fmt(n)+'원' : '—';
  const pct = n => Number.isFinite(n) ? (n>0?'+':'')+n.toFixed(2)+'%' : '—';
  function el(tag, text='', cls='') {
    const x = document.createElement(tag);
    x.textContent = text;
    x.className = cls;
    return x;
  }
  function metric(label, value, n) {
    const box = el('div','','jointMetric');
    box.append(el('small',label), el('b',value,n>0?'up':n<0?'down':''));
    return box;
  }
  async function readJSON(stream, limit) {
    const reader = stream.getReader(), decoder = new TextDecoder('utf-8',{fatal:true});
    let text = '';
    while (true) {
      const {done,value} = await reader.read();
      if (done) break;
      limit -= value.length;
      if (limit < 0) { await reader.cancel(); throw Error(); }
      text += decoder.decode(value,{stream:true});
    }
    return JSON.parse(text + decoder.decode());
  }
  async function open(item, c) {
    if (![legacy,current].includes(item?.version) || item.date !== c.date || item.recipient !== c.recipient ||
        typeof item.packet !== 'string' || item.packet.length !== 4*Math.ceil((size+412)/3)) throw Error();
    const buf = Uint8Array.from(atob(item.packet), x=>x.charCodeAt(0));
    if (buf.length !== size+412) throw Error();
    const aes = await crypto.subtle.unwrapKey('raw',buf.subarray(0,384),c.key,
      {name:'RSA-OAEP'},{name:'AES-GCM'},false,['decrypt']);
    const raw = await crypto.subtle.decrypt({name:'AES-GCM',iv:buf.subarray(384,396),
      additionalData:new TextEncoder().encode('EngiStock/Pattern/1')},aes,buf.subarray(396));
    const length = new DataView(raw).getUint32(0);
    if (length < 20 || length > size-4) throw Error();
    const stream = new Blob([new Uint8Array(raw,4,length)]).stream().pipeThrough(new DecompressionStream('gzip'));
    return validate(await readJSON(stream,16*1024*1024),c.date,item.version);
  }
  function resetChart() {
    active = null;
    hover = -1;
    if (dialog.open) dialog.close();
    canvas.width = canvas.width;
    for (const id of ['patternName','patternDates','patternQuote']) $(id).textContent = '';
  }
  function clear() {
    if (!session) return;
    session.controller?.abort();
    session = null;
    resetChart();
    rows.replaceChildren();
    summary.replaceChildren();
    note.textContent = '';
    reload.disabled = false;
  }
  function showStatus(c) {
    note.textContent = date(c.date)+' 종가 기준 · '+(c.stale?'최신 시세 미확인 · 이전 자료':'시세 기준일 일치');
  }
  async function load(c) {
    c.checked = Date.now();
    c.loading = reload.disabled = true;
    note.textContent = date(c.date)+' 관찰 기록 확인 중…';
    try {
      for (const endpoint of [url+'?t='+c.checked,'./pattern-latest.json']) {
        if (session !== c) return;
        c.controller = new AbortController();
        const timeout = setTimeout(()=>c.controller.abort(),9000);
        try {
          const res = await fetch(endpoint,{cache:'no-store',credentials:'omit',
            referrerPolicy:'no-referrer',signal:c.controller.signal});
          if (!res.ok) continue;
          const data = await open(await readJSON(res.body,701000),c);
          if (session !== c) return;
          resetChart();
          render(data);
          c.loaded = true;
          showStatus(c);
          return;
        } catch {
          // Do not log packet contents or candidate identifiers.
        } finally { clearTimeout(timeout); }
      }
      if (session === c) note.textContent = date(c.date)+' 갱신 대기 · '+
        (c.loaded?'마지막으로 확인한 기록입니다.':'기록을 확인할 수 없어 후보 수를 표시하지 않습니다.');
    } finally {
      if (session === c) c.loading = reload.disabled = false;
    }
  }
  function update(c) {
    if (panel.hidden || !day(c.date)) { clear(); return; }
    if (session && (session.date !== c.date || session.key !== c.key ||
        session.recipient !== c.recipient || session.demo !== c.demo)) clear();
    if (!session) session = {...c,checked:0};
    if (c.demo || !c.key || !c.recipient) {
      note.textContent = '패턴 관찰 기록은 개인 대시보드에서만 확인할 수 있습니다.';
      reload.disabled = true;
      return;
    }
    if (session.stale !== c.stale) {
      session.stale = c.stale;
      if (session.loaded && !session.loading) showStatus(session);
    }
    if (!session.loading && !session.loaded && Date.now()-session.checked > 60000) load(session);
  }
  reload.onclick = () => {
    if (session?.key && !session.demo && !session.loading) load(session);
  };
  window.addEventListener('pagehide',clear);

  const states = {
    waiting:'진입 대기', holding:'보유 중', tp:'목표 도달', sl:'손절',
    expired:'미체결', timeout:'만기', interrupted:'시세 단절', blocked:'진입 제외'
  };
  const score = n => Number.isFinite(n) && n >= 0 && n <= 100;
  const tag = s => typeof s === 'string' && s.length > 0 && s.length <= 24;
  const shape = (s,d) => typeof s?.code === 'string' && /^[A-Z0-9]{6}$/.test(s.code) &&
    typeof s.name === 'string' && s.name.length <= 100 && ['KOSPI','KOSDAQ'].includes(s.market) &&
    day(s.signal) && s.signal <= d && positive(s.pivot) && tag(s.pattern) && score(s.sim);
  const stock = (s,d) => shape(s,d) && score(s.dual);
  const validStats = a => a && ['signals','filled','closed',...Object.keys(states)].every(k=>count(a[k])) &&
    (a.win===null || (Number.isFinite(a.win) && a.win>=0 && a.win<=1)) &&
    [a.net,a.payoff].every(n=>n===null || Number.isFinite(n));
  function validate(data,d,version) {
    const a = data?.stats;
    if (data?.version !== version || data.date !== d || typeof data.preview !== 'boolean' ||
        !(data.firstLive === null || (day(data.firstLive) && data.firstLive <= d)) ||
        ![data.scanned,data.watchCount,data.similarCount,data.overlapCount].every(count) ||
        data.overlapCount > Math.min(data.watchCount,data.similarCount) ||
        Math.max(data.watchCount,data.similarCount) > data.scanned ||
        !Array.isArray(data.candidates) || !Array.isArray(data.ledger) ||
        data.candidates.length > 5000 || data.ledger.length > 10000 ||
        !(data.dropped==null || count(data.dropped)) ||
        !(data.liquidLabel==null || (typeof data.liquidLabel==='string' && data.liquidLabel.length<=80)) ||
        !validStats(a) || (data.compare!=null && (!validStats(data.compare.win) ||
          !validStats(data.compare.dual)))) throw Error();
    const seen = new Set();
    for (const s of data.candidates) {
      if (!stock(s,d) || s.signal !== d || seen.has(s.code) || !positive(s.close) ||
          !tag(s.lowPattern) || !score(s.lowSim) || !tag(s.wId) || !tag(s.lId) ||
          ![s.edge,s.delta,s.cash,s.wDist].every(Number.isFinite) || Math.abs(s.edge) > 1 ||
          s.cash < 0 || s.wDist < 0 || !(s.earlyBear == null || typeof s.earlyBear === 'boolean') ||
          !(s.liquid==null || typeof s.liquid==='boolean') ||
          ![s.watch,s.similar,s.overlap].every(b=>typeof b==='boolean') ||
          !(s.watch || s.similar) || s.overlap !== (s.watch && s.similar)) throw Error();
      seen.add(s.code);
      if (s.bars != null) {
        if (!Array.isArray(s.bars) || s.bars.length > 500) throw Error();
        let prev = '';
        for (const b of s.bars) {
          if (!Array.isArray(b) || b.length!==6 || !day(b[0]) || b[0]<=prev || b[0]>d ||
              !b.slice(1,5).every(positive) || !Number.isFinite(b[5]) || b[5]<0 ||
              b[2]<Math.max(b[1],b[4]) || b[3]>Math.min(b[1],b[4])) throw Error();
          prev = b[0];
        }
        if (s.bars.length && (prev!==d || s.bars.at(-1)[4]!==s.close)) throw Error();
      }
    }
    if (data.candidates.filter(s=>s.overlap).length !== data.overlapCount ||
        data.candidates.filter(s=>s.watch).length > data.watchCount ||
        data.candidates.filter(s=>s.similar).length > data.similarCount) throw Error();
    const shadow = version === legacy && data.shadow === undefined ? [] : data.shadow;
    if (!Array.isArray(shadow) || shadow.length > (data.dropped ?? 0) ||
        (version === legacy && shadow.length)) throw Error();
    const unverified = new Set();
    for (const s of shadow) {
      if (!shape(s,d) || s.signal !== d || seen.has(s.code) || !positive(s.close) ||
          !Number.isFinite(s.gap) || !count(s.missing)) throw Error();
      seen.add(s.code);
      unverified.add(s.code);
    }
    seen.clear();
    for (const s of data.ledger) {
      if (s?.signal === d && unverified.has(s.code)) throw Error();
      if (!stock(s,d) || seen.has(s.code+s.signal) || !Object.hasOwn(states,s.status) ||
          !count(s.age) || typeof s.timely !== 'boolean' || !(s.ret===null || Number.isFinite(s.ret)) ||
          ![s.entry,s.exit].every(p=>p===null || positive(p)) ||
          ![s.entryDate,s.exitDate].every(t=>t===null || (day(t) && t>=s.signal && t<=d)) ||
          (s.exitDate && (!s.entryDate || s.exitDate<s.entryDate))) throw Error();
      seen.add(s.code+s.signal);
    }
    return data;
  }

  const percent = n => Number.isFinite(n) ? pct(100*n) : '—';
  const points = n => n.toFixed(1)+'점';
  function header(s, label) {
    const head = el('div','','deskHead');
    head.append(el('strong',s.name || s.code),el('span',label,'pt-badge'));
    return head;
  }
  function candidate(s,liquidLabel) {
    const card = el('article','','mPick pt-item'), facts = el('div','','jointFacts');
    const state = s.overlap?'공통 후보':s.watch?'관찰 후보':'유사 후보';
    facts.append(metric('종가',won(s.close)),metric('피벗',won(s.pivot)),
      metric('돌파형 · '+s.pattern,points(s.sim)),metric('저점형 · '+s.lowPattern,points(s.lowSim)),
      metric('순우위',percent(s.edge),s.edge),metric('우위 변화',pct(100*s.delta).replace('%','%p'),s.delta),
      metric('거래대금 비율',s.cash.toFixed(2)+'배'),metric('양방향 백분위',s.dual.toFixed(1)));
    card.append(header(s,state),el('p',s.market+' · '+s.code),facts,
      el('p','성공형 '+s.wId+' · 실패형 '+s.lId+' · 성공형 거리 '+s.wDist.toFixed(3)));
    if (s.earlyBear != null) card.append(el('p',s.earlyBear?'전반부 약세 우위':'전반부 약세 우위 아님','pt-flag'));
    if (s.liquid != null) card.append(el('p',liquidLabel ? liquidLabel+(s.liquid?' 이상':' 미만') :
      '거래대금 기준 '+(s.liquid?'충족':'미달')));
    if (s.bars?.length) {
      const button = el('button','일봉 · 거래대금 보기','jointOpen');
      button.onclick = ()=>showChart(s);
      card.append(button);
    }
    return card;
  }
  function priceOnly(s) {
    const card = el('article','','mPick pt-item'), facts = el('div','','jointFacts');
    facts.append(metric('종가',won(s.close)),metric('고점까지',(100*Math.abs(s.gap)).toFixed(2)+'%'),
      metric('돌파형 · '+s.pattern,points(s.sim)),metric('거래대금 누락',fmt(s.missing)+'일'));
    card.append(header(s,'가격만 참고'),el('p',s.market+' · '+s.code),facts);
    return card;
  }
  function record(s) {
    const item = el('article','','mPick pt-item');
    const explanation = s.timely ? '' : ' · 장전 미확정, 집계 제외';
    item.append(header(s,states[s.status]),el('p',s.market+' · '+s.code+' · '+date(s.signal)+' 포착'+explanation),
      el('p',s.pattern+' · 유사도 '+points(s.sim)+' · 백분위 '+s.dual.toFixed(1)+' · '+s.age+'거래일 경과'));
    const facts = el('div','','jointFacts');
    facts.append(metric(s.entryDate?'진입 '+date(s.entryDate):'진입가',won(s.entry)),
      metric(s.exitDate?'종료 '+date(s.exitDate):'종료가',won(s.exit)),
      metric('피벗',won(s.pivot)),metric(s.status==='holding'?'평가 수익률':'수익률',percent(s.ret),s.ret));
    item.append(facts);
    return item;
  }
  function list(title,groups,make,description='') {
    const host = el('section','','pt-list'), controls = el('div','','filters');
    const cards = el('div','','pt-cards'), more = el('button','더 보기','pt-more');
    controls.setAttribute('role','group');
    controls.setAttribute('aria-label',title+' 필터');
    const hint = el('p'), warning = el('strong');
    const buttons = groups.map(([name,items,renderItem=make,help=description])=>{
      const b = el('button',name+' '+fmt(items.length));
      b.onclick = ()=>{
        for (const button of buttons) button.setAttribute('aria-pressed',String(button===b));
        hint.textContent = help;
        hint.hidden = !help || renderItem===priceOnly;
        warning.hidden = renderItem!==priceOnly;
        warning.textContent = warning.hidden ? '' : help;
        cards.replaceChildren();
        let pos = 0;
        more.onclick = ()=>{
          for (const item of items.slice(pos,pos+12)) cards.append(renderItem(item));
          pos += 12;
          more.hidden = pos >= items.length;
          more.textContent = '더 보기 · '+fmt(Math.max(0,items.length-pos))+'건 남음';
        };
        more.onclick();
        if (!items.length) cards.append(el('p','해당하는 기록이 없습니다.','empty'));
      };
      controls.append(b);
      return b;
    });
    const top = el('div','','deskHead');
    top.append(el('h3',title),controls);
    host.append(top,hint,warning,cards,more);
    buttons[0].onclick();
    return host;
  }
  function comparison(data) {
    const host = el('section','','pt-compare');
    const table = el('table');
    function line(label,format) {
      const tr = el('tr'), th = el('th',label);
      th.scope = 'row';
      tr.append(th,el('td',format(data.win)),el('td',format(data.dual)));
      table.append(tr);
    }
    const titles = el('tr');
    for (const label of ['누적 지표','성공형 근접 순','거리 차 순']) titles.append(el('th',label));
    table.append(titles);
    line('신호 / 체결',a=>fmt(a.signals)+' / '+fmt(a.filled));
    line('보유 / 종료',a=>fmt(a.holding)+' / '+fmt(a.closed));
    line('승률',a=>percent(a.win));
    line('평균 순수익률',a=>percent(a.net));
    line('평균 손익비',a=>a.payoff===null?'—':a.payoff.toFixed(2)+'배');
    host.append(el('h3','선정 방식별 모의 성과'),table,
      el('p','두 방식은 각각 별도로 집계하며 공통 후보의 모의 기록에는 합산하지 않습니다.','help'));
    return host;
  }
  function render(d) {
    const a = d.stats, records = [...d.ledger].sort((a,b)=>b.signal.localeCompare(a.signal));
    const picks = [...d.candidates].sort((a,b)=>Number(b.overlap)-Number(a.overlap));
    const total = d.watchCount+d.similarCount-d.overlapCount;
    const head = el('div','','pt-metrics');
    head.append(metric('검사 종목',fmt(d.scanned)),metric('관찰 후보',fmt(d.watchCount)),
      metric('유사 후보',fmt(d.similarCount)),metric('공통 후보',fmt(d.overlapCount)));
    const stamp = el('p',d.preview?'과거 기준일 재현 · 누적 성과에서 제외':
      d.firstLive?'모의 기록 시작 '+date(d.firstLive):'모의 기록 시작 전','pt-mode');
    const live = records.filter(s=>['holding','waiting'].includes(s.status));
    const closed = records.filter(s=>['tp','sl','timeout'].includes(s.status));
    const other = records.filter(s=>['expired','blocked','interrupted'].includes(s.status));
    const stats = el('div','','pt-metrics');
    stats.append(metric('누적 신호 / 체결',fmt(a.signals)+' / '+fmt(a.filled)),
      metric('진입 대기 / 보유',fmt(a.waiting)+' / '+fmt(a.holding)),metric('종료 건수',fmt(a.closed)+'건'),
      metric('승률',percent(a.win)),metric('평균 순수익률',percent(a.net),a.net),
      metric('평균 손익비',a.payoff===null?'—':a.payoff.toFixed(2)+'배'),
      metric('목표 / 손절 / 만기',[a.tp,a.sl,a.timeout].join(' / ')),
      metric('미체결 / 제외 / 단절',[a.expired,a.blocked,a.interrupted].join(' / ')));
    const warn = (total>picks.length ? ' · 전체 '+fmt(total)+'건 중 '+fmt(picks.length)+'건 표시' : '')+
      (d.dropped ? ' · 거래대금 자료 누락 '+fmt(d.dropped)+'건' : '');
    const groups = [['전체',picks],['공통',picks.filter(s=>s.overlap)],
      ['관찰',picks.filter(s=>s.watch)],['유사',picks.filter(s=>s.similar)]];
    if (d.version===current) groups.push(['가격만 참고',d.shadow,priceOnly,
      '거래대금 미확인 · 가격만 사용 · 모의 성과 제외. 전체 후보 수에 포함하지 않습니다.']);
    const candidates = list('기준일 후보',groups,s=>candidate(s,d.liquidLabel),
      '공통 후보를 먼저 표시합니다. 유사도와 백분위는 관찰용 지표입니다.'+warn);
    const ledger = list('진행 및 최근 기록',[['전체',records],['진행',live],['종료',closed],['기타',other]],record);
    summary.replaceChildren(stamp,head);
    const results = el('section','','pt-results');
    results.append(el('h3','공통 후보 모의 성과'),stats,
      el('p','장전 확정 신호만 누적합니다. 승률·평균 순수익률·손익비는 종료된 거래 기준입니다.','help'));
    if (d.compare) results.append(comparison(d.compare));
    results.append(ledger);
    const modes = el('div','','filters pt-modes');
    modes.setAttribute('role','group');
    modes.setAttribute('aria-label','패턴 관찰 메뉴');
    for (const [name,target] of [['후보 보기',candidates],['모의 성과 · 기록',results]]) {
      const button = el('button',name);
      button.onclick = ()=>{
        candidates.hidden = target !== candidates;
        results.hidden = target !== results;
        for (const b of modes.children) b.setAttribute('aria-pressed',String(b===button));
      };
      modes.append(button);
    }
    modes.firstChild.onclick();
    rows.replaceChildren(modes,candidates,results);
  }

  // The lower plot uses won turnover, not the share volume in B/M charts.
  function showChart(s) {
    active = s;
    hover = s.bars.length-1;
    $('patternName').textContent = (s.name || s.code)+' · '+s.market;
    $('patternDates').textContent = date(s.bars[0][0])+' ~ '+date(s.signal)+' · 피벗 '+won(s.pivot);
    dialog.showModal();
    dialog.scrollTop = 0;
    draw();
  }
  function draw() {
    if (!active || !dialog.open) return;
    const {bars,pivot} = active, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const r = Math.min(3,window.devicePixelRatio || 1), ctx = canvas.getContext('2d');
    canvas.width = Math.round(w*r);
    canvas.height = Math.round(h*r);
    ctx.scale(r,r);
    ctx.font = '11px system-ui,sans-serif';
    const left = 10, right = w-76, top = 16, bottom = h-100, base = h-25;
    const step = (right-left)/bars.length, x = i=>left+(i+.5)*step;
    const high = Math.max(pivot,...bars.map(b=>b[2])), low = Math.min(pivot,...bars.map(b=>b[3]));
    const pad = Math.max((high-low)*.06,1), y = p=>top+(high+pad-p)*(bottom-top)/(high-low+2*pad);
    const max = Math.max(1,...bars.map(b=>b[5])), width = Math.max(1,step*.65);
    function line(x1,y1,x2,y2,color) {
      ctx.strokeStyle = color;
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.fillStyle = '#4d6276';
    ctx.textAlign = 'right';
    for (let i=0;i<5;i++) {
      const p = low+(high-low)*i/4;
      line(left,y(p),right,y(p),'#dfe7ed');
      if (Math.abs(y(p)-y(pivot))>15) ctx.fillText(fmt(p),w-6,y(p)+4);
    }
    line(left,bottom+9,right,bottom+9,'#dfe7ed');
    ctx.fillText('거래대금',w-6,bottom+28);
    for (const [i,b] of bars.entries()) {
      const [,open,hi,lo,close,amount] = b, color = close>=open?'#cb414a':'#3672aa';
      line(x(i),y(hi),x(i),y(lo),color);
      ctx.fillStyle = color;
      ctx.fillRect(x(i)-width/2,y(Math.max(open,close)),width,Math.max(1,Math.abs(y(open)-y(close))));
      ctx.globalAlpha = .55;
      ctx.fillRect(x(i)-width/2,base,width,-amount/max*(base-bottom-15));
      ctx.globalAlpha = 1;
    }
    ctx.setLineDash([5,4]);
    line(left,y(pivot),right,y(pivot),'#b27300');
    ctx.fillStyle = '#905a03';
    ctx.fillText(fmt(pivot),w-6,y(pivot)+4);
    line(x(hover),top,x(hover),base,'#48687c');
    ctx.fillStyle = '#345879';
    const [t,o,hi,lo,c,amt] = bars[hover];
    ctx.textAlign = 'center';
    ctx.fillText(date(t),Math.max(42,Math.min(w-42,x(hover))),h-7);
    $('patternQuote').textContent = date(t)+' · 시 '+fmt(o)+' · 고 '+fmt(hi)+' · 저 '+fmt(lo)+
      ' · 종 '+fmt(c)+' · 거래대금 '+fmt(amt)+'원';
  }
  function inspect(event) {
    if (!active) return;
    const x = event.clientX-canvas.getBoundingClientRect().left, n = active.bars.length;
    hover = Math.min(n-1,Math.max(0,Math.floor((x-10)*n/(canvas.clientWidth-86))));
    draw();
  }
  $('patternClose').onclick = resetChart;
  dialog.addEventListener('cancel',resetChart);
  canvas.addEventListener('pointermove',inspect);
  canvas.addEventListener('pointerdown',inspect);
  canvas.addEventListener('keydown',e=>{
    if (!active || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    hover = Math.min(active.bars.length-1,Math.max(0,hover+(e.key==='ArrowLeft'?-1:1)));
    draw();
  });
  new ResizeObserver(draw).observe(canvas);
  window.EngiPattern = Object.freeze({update,clear});
})();
