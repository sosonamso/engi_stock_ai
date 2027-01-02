(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const view = $('sectorView'), root = $('sectorPanel'), reload = $('sectorReload'), note = $('sectorNote');
  const display = window.EngiSectorDisplay;
  if (!view || !root || !reload || !note || !display) return;
  const version = 'engistock.sector.1', size = 700000;
  const iso = d => d.slice(0,4)+'-'+d.slice(4,6)+'-'+d.slice(6);
  const day = d => typeof d==='string' && /^20\d{6}$/.test(d) && Number.isFinite(Date.parse(iso(d))) &&
    new Date(iso(d)).toISOString().startsWith(iso(d));
  const finite = Number.isFinite;
  const text = x => typeof x === 'string' && x.length<=500;
  const endpoints = [
    'https://raw.githubusercontent.com/sosonamso/engi_stock_ai/main/sector-latest.json',
    'https://api.github.com/repos/sosonamso/engi_stock_ai/contents/sector-latest.json?ref=main',
    './sector-latest.json'
  ];
  let active;
  function check(doc,date) {
    const s = doc?.body;
    if (doc?.version !== version || doc.date !== date || s?.day !== iso(date) ||
        !text(s.observed) || !text(s.desc_day) || !text(s.nh_note) || !text(s.theme_note) ||
        !(s.total>0 && finite(s.total)) || !s.stocks || !Array.isArray(s.groups) ||
        !s.groups.length || s.groups.length>5000 || !s.coverage) throw Error();
    const known = id => typeof id==='string' && /^[A-Z0-9]{6}$/.test(id) && Object.hasOwn(s.stocks,id);
    const stocks = Object.entries(s.stocks);
    if (!stocks.length || stocks.length>10000) throw Error();
    for (const [id,x] of stocks) {
      if (!known(id) || !text(x.name) || !text(x.market) || !Array.isArray(x.peers) || !x.peers.every(known) ||
          !Array.isArray(x.series) || x.series.length!==25 || !x.series.every(v=>finite(v)&&v>0) || !(x.mult>0 && x.price>0 && x.high>0) ||
          ![x.price,x.amt,x.r5,x.ex,x.mult,x.gap,x.high].every(finite) ||
          typeof x.ran!=='boolean' || typeof x.broke!=='boolean') throw Error();
    }
    for (const g of s.groups) {
      if (!['industry','theme','nh'].includes(g.type) || !text(g.label) || !text(g.key) ||
          !Number.isSafeInteger(s.coverage[g.type]) || !Array.isArray(g.members) || !g.members.length ||
          !g.members.every(known) || !g.members.includes(g.largest) || !Array.isArray(g.ready) ||
          !g.ready.every(id=>g.members.includes(id)) || ![g.hot,g.wide,g.led].every(v=>typeof v==='boolean') ||
          ![g.flow,g.share,g.base,g.delta,g.breadth,g.dominance,g.exflow,g.exbreadth,g.lead_flow,g.lead_breadth].every(finite)) throw Error();
    }
    return s;
  }
  async function read(stream,limit) {
    const r = stream.getReader(), decoder = new TextDecoder('utf-8',{fatal:true});
    let out = '';
    for (;;) {
      const {value,done} = await r.read();
      if (done) return JSON.parse(out+decoder.decode());
      if ((limit-=value.length)<0) { await r.cancel(); throw Error(); }
      out+=decoder.decode(value,{stream:true});
    }
  }
  async function open(item,c) {
    if (typeof item.packet!=='string' || item.packet.length!==4*Math.ceil((size+412)/3)) throw Error();
    const b = Uint8Array.from(atob(item.packet),a=>a.charCodeAt(0));
    if (b.length!==size+412) throw Error();
    const aes = await crypto.subtle.unwrapKey('raw',b.subarray(0,384),c.key,
      {name:'RSA-OAEP'},{name:'AES-GCM'},false,['decrypt']);
    const raw = await crypto.subtle.decrypt({name:'AES-GCM',iv:b.subarray(384,396),
      additionalData:new TextEncoder().encode('EngiStock/Sector/1')},aes,b.subarray(396));
    const n = new DataView(raw).getUint32(0);
    if (n<20 || n>size-4) throw Error();
    const bytes = new Blob([new Uint8Array(raw,4,n)]).stream().pipeThrough(new DecompressionStream('gzip'));
    return check(await read(bytes,8*1024*1024),c.date);
  }
  function clear() {
    active?.controller?.abort();
    active=null;
    display.clear(root);
    note.textContent='';
    reload.disabled=false;
  }
  function status(c) {
    note.textContent=iso(c.date)+' 종가 기준 · '+(c.stale?'장전 시세 갱신 여부를 확인하세요.':'장전 점검과 기준일 일치');
  }
  async function load(c) {
    if (c.loading || c.demo || !c.key || !c.recipient || active!==c || view.hidden) return;
    c.loading=reload.disabled=true;
    display.clear(root);
    c.loaded=false;
    c.checked=Date.now();
    note.textContent='업종별 거래대금과 참여 종목 확인 중…';
    let mismatch='';
    try {
      for (const endpoint of endpoints) {
        if (active!==c || view.hidden) return;
        const controller=c.controller=new AbortController();
        const timeout=setTimeout(()=>controller.abort(),10000);
        const api=endpoint.includes('api.github.com');
        try {
          const r=await fetch(endpoint+(api?'&':'?')+'t='+c.checked,{cache:'no-store',referrerPolicy:'no-referrer',
            credentials:'omit',signal:controller.signal,headers:api?{Accept:'application/vnd.github.raw+json'}:{}});
          if (!r.ok) continue;
          const item=await read(r.body,940000);
          if (active!==c) return;
          if (item?.version!==version || item.recipient!==c.recipient || !day(item.date)) continue;
          if (item.date!==c.date) { if (item.date>mismatch) mismatch=item.date; continue; }
          const doc=await open(item,c);
          if (active!==c || view.hidden) return;
          display.render(root,doc);
          c.loaded=true;
          status(c);
          return;
        } catch {
          if (active===c) display.clear(root);
        } finally { clearTimeout(timeout); }
      }
      if (active===c) note.textContent=mismatch?
        '장전 점검 '+iso(c.date)+' · 섹터 '+iso(mismatch)+' · 기준일이 달라 갱신을 기다리고 있습니다.':
        iso(c.date)+' 자료를 확인하지 못했습니다. 잠시 후 다시 확인해 주세요.';
    } finally {
      if (active===c) c.loading=reload.disabled=false;
    }
  }
  function update(c) {
    if (view.hidden || !day(c.date)) return clear();
    if (active && ['date','key','recipient','demo'].some(k=>active[k]!==c[k])) clear();
    if (!active) active={...c,checked:0};
    active.stale=c.stale;
    if (c.demo || !c.key || !c.recipient) {
      note.textContent='섹터별 거래대금과 종목은 개인 대시보드에서만 볼 수 있습니다.';
      reload.disabled=true;
      return;
    }
    if (active.loaded) status(active);
    else if (Date.now()-active.checked>180000) load(active);
  }
  reload.onclick=()=>{if (active) load(active);};
  window.addEventListener('pagehide',clear);
  window.EngiSector={update,clear};
})();
