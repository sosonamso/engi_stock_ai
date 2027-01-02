// Presentation only. The host passes a verified, already-opened sector snapshot.
(() => {
  'use strict';
  const number = new Intl.NumberFormat('ko-KR');
  const num = n => number.format(Math.round(n));
  const sign = n => n < 0 ? '−' : n > 0 ? '+' : '';
  const tone = n => n < 0 ? 'sf-down' : n > 0 ? 'sf-up' : '';
  const pct = (x, digits = 1) => (x * 100).toFixed(digits) + '%';
  const change = n => sign(n) + pct(Math.abs(n));
  const times = x => x.toFixed(2) + '배';
  const won = n => n >= 1e12 ? (n / 1e12).toFixed(2) + '조 원' :
    n >= 1e8 ? num(n / 1e8) + '억 원' : num(n / 1e4) + '만 원';
  const diff = n => sign(n) + won(Math.abs(n));
  const clean = s => s.normalize('NFKC').toLowerCase().replace(/\s+/g, '');
  const types = {industry:'세부 업종', theme:'네이버 테마', nh:'나무 업종'};
  function el(tag, value, cls) {
    const node=document.createElement(tag);
    if (cls) node.className=cls;
    if (value != null) node.textContent=value;
    return node;
  }
  function box(cls, ...children) {
    const node=el('div', null, cls);
    node.append(...children);
    return node;
  }
  const small = text => el('small', text);
  const bold = (text, cls) => el('b', text, cls);
  const line = (...nodes) => box('sf-line', ...nodes);
  const label = (text, cls) => el('span', text, 'sf-tag ' + (cls || ''));
  function button(title, cls, action) {
    const node=el('button',title,cls);
    node.type='button';
    node.addEventListener('click',action);
    return node;
  }
  function jump(node) {
    node.focus({preventScroll:true});
    node.scrollIntoView({block:'start'});
  }
  function chart(names, series) {
    const ns='http://www.w3.org/2000/svg';
    const svg=document.createElementNS(ns,'svg');
    svg.setAttribute('viewBox','0 0 416 165');
    svg.setAttribute('role','img');
    function draw(tag, attrs, value) {
      const n=document.createElementNS(ns,tag);
      for (const [key,x] of Object.entries(attrs)) n.setAttribute(key,String(x));
      if (value) n.textContent=value;
      svg.append(n);
    }
    const a=series.map(v => v.map(x => x / v[0] * 100));
    const low=Math.floor(Math.min(98,...a.flat())), high=Math.ceil(Math.max(102,...a.flat()));
    const x=i=>41+360*i/(a[0].length-1), y=v=>14+(high-v)*117/(high-low);
    const desc=names.map((name,j)=> name+' '+a[j].at(-1).toFixed(1)).join(', ');
    svg.setAttribute('aria-label',a[0].length+'거래일 종가를 첫날 100으로 환산한 경로. 마지막 값 '+desc);
    for (const v of [high,100,low]) {
      draw('line',{x1:41,y1:y(v),x2:401,y2:y(v),class:v===100?'sf-base':'sf-gridline'});
      if (v===100 || Math.abs(y(v)-y(100))>14)
        draw('text',{x:34,y:y(v)+4,'text-anchor':'end'},String(v));
    }
    a.forEach((values,j)=>{
      const points=values.map((v,i)=>x(i)+','+y(v)).join(' ');
      draw('polyline',{points,class:j?'sf-alt':'sf-primary'});
      draw('circle',{cx:401,cy:y(values.at(-1)),r:3,class:j?'sf-alt':'sf-primary'});
    });
    draw('text',{x:41,y:156},'첫날');
    draw('text',{x:401,y:156,'text-anchor':'end'},'기준일');
    return svg;
  }
  function clear(root) {
    root.replaceChildren();
  }
  function render(root, doc) {
    clear(root);
    const stocks=doc.stocks, codes=Object.keys(stocks);
    const norm=new Map(codes.map(k=>[k,clean(k+' '+stocks[k].name)]));
    const before=c=>stocks[c].amt/stocks[c].mult;
    const totalBefore=codes.reduce((s,c)=>s+before(c),0);
    const marketChange=doc.total/totalBefore-1;
    const all=doc.groups.map(g=>{
      const amounts=g.members.reduce((s,c)=>s+stocks[c].amt-before(c),0);
      const rest=amounts-(stocks[g.largest].amt-before(g.largest));
      return {g,amounts,rest,term:clean(g.label+' '+g.key)};
    });
    const overview=box('sf-market',
      box('',small('최근 5일 일평균 거래대금'),line(bold(won(doc.total)),bold(change(marketChange),tone(marketChange)))),
      box('',small('직전 20일 평균 '+won(totalBefore)),small(doc.day+' 종가 · '+num(codes.length)+'종목')));
    const tabs=box('sf-tabs');
    tabs.setAttribute('role','group');
    tabs.setAttribute('aria-label','그룹 분류');
    const search=el('input');
    search.type='search';
    search.maxLength=60;
    search.autocomplete='off';
    search.spellcheck=false;
    search.placeholder='업종 · 테마 · 종목명 · 코드 검색';
    search.setAttribute('aria-label',search.placeholder);
    const source=el('p',null,'sf-source');
    const facts=box('sf-facts');
    const sort=el('select');
    sort.setAttribute('aria-label','그룹 정렬');
    for (const [value,title] of [
      ['wide','확산 우선'], ['rest','1위 제외 증가액순'], ['amounts','전체 증가액순'],
      ['delta','점유율 증가순'], ['share','거래대금순'], ['led','선도주 돌파순']
    ]) {
      const option=el('option',title); option.value=value; sort.append(option);
    }
    const tally=el('h3');
    tally.setAttribute('aria-live','polite');
    const rows=box('sf-rows'), detail=box('sf-box sf-detail'), focus=box('sf-box sf-focus');
    const pageNumber=small('');
    const prev=button('이전','',()=>turn(-1)), next=button('다음','',()=>turn(1));
    const list=box('sf-box sf-list',line(tally,sort),rows,line(prev,pageNumber,next),
      el('p','증감은 일평균 거래대금 기준입니다. 1위 제외 금액은 최근 5일 대금이 가장 큰 종목을 두 기간에서 모두 뺀 결과입니다.'));
    for (const x of [list,detail,focus]) x.tabIndex=-1;
    const help=el('details',null,'sf-help');
    help.append(el('summary','자료 기준과 해석'),
      el('p','거래대금 점유율은 그룹이 시장 거래대금에서 차지한 비중입니다. 최근 5일을 그 직전 20일과 비교했습니다. 순매수액과 구별해 주세요.'),
      el('p','강세 비율은 5일 수익률이 소속 시장의 중앙값을 넘은 종목의 비중입니다. 확산 그룹은 대금 1위를 빼도 점유율과 강세 비율 기준을 충족합니다. 집중 그룹은 1위 포함 시에만 충족합니다.'),
      el('p','선도 순위와 거래대금 순위는 다를 수 있습니다. 돌파 전 후보는 최근 종가 돌파가 없고 고점에 가까운 종목입니다. 고점 차이는 20일 고점 대비 현재 종가가 낮은 비율입니다.'),
      el('p','분류 확인 '+doc.observed.replace('T',' ')+' · 상장사 업종표 '+doc.desc_day),
      el('p',doc.nh_note),el('p',doc.theme_note));
    let type='industry', query='', page=0, group=null, filtered=[], chosen='';
    const pageSize=6;
    for (const [key,title] of Object.entries(types)) {
      const t=button(title,'',()=>{type=key; refresh();});
      t.dataset.kind=key;
      tabs.append(t);
    }
    function matches(code) { return !!query && norm.get(code).includes(query); }
    function refresh() {
      query=clean(search.value);
      for (const t of tabs.children) t.setAttribute('aria-pressed',String(t.dataset.kind===type));
      source.textContent=type==='theme' ? doc.theme_note+' · 여러 테마에 중복 포함될 수 있습니다.' :
        type==='nh' ? doc.nh_note : '업종표 '+doc.desc_day+' · '+num(doc.coverage.industry)+'종목 일치';
      const field=sort.value;
      const order={wide:r=>Number(r.g.wide), rest:r=>r.rest, amounts:r=>r.amounts,
        delta:r=>r.g.delta, share:r=>r.g.share, led:r=>Number(r.g.led)}[field];
      filtered=all.filter(r=>r.g.type===type && (!query || r.term.includes(query) || r.g.members.some(matches)))
        .sort((a,b)=>order(b)-order(a)||b.rest-a.rest||b.g.delta-a.g.delta);
      const wide=filtered.filter(r=>r.g.wide);
      const strong=wide.filter(r=>r.rest>0 && r.amounts>0);
      const narrow=filtered.filter(r=>r.g.hot && !r.g.wide);
      facts.replaceChildren(...[['확산',wide.length],['확산 중 금액도 증가',strong.length],['집중',narrow.length]]
        .map(([k,v])=>box('',small(k),bold(num(v)+'개'))));
      facts.hidden=!filtered.length;
      tally.textContent=types[type]+' '+num(filtered.length)+'개';
      page=0;
      group=filtered[0];
      showList();
      if (group) showGroup();
      else {
        const found=codes.filter(matches);
        detail.replaceChildren(el('h3','해당 그룹이 없습니다'),
          el('p','검색어를 줄이거나 다른 분류를 선택해 보세요. 소규모 그룹은 빠질 수 있습니다.'));
        focus.hidden=true;
        focus.replaceChildren();
        if (found.length) {
          detail.append(el('h4','종목 검색 결과 · 최대 8개'));
          for (const c of found.slice(0,8)) detail.append(quote(c));
          showStock(found[0]);
        }
      }
    }
    function turn(offset) {
      page+=offset;
      group=filtered[page*pageSize];
      showList(); showGroup(); jump(list);
    }
    function status(g) {
      return g.wide ? label('확산','sf-green') : g.hot ? label('집중','sf-gold') : label('관찰');
    }
    function showList() {
      rows.replaceChildren();
      const end=Math.ceil(filtered.length/pageSize);
      pageNumber.textContent=(end?page+1:0)+' / '+end;
      prev.disabled=page<=0; next.disabled=page>=end-1;
      if (!end) return;
      const whole=sort.value==='amounts';
      rows.append(box('sf-grid sf-head',small('그룹 · 강세 비율'),small('점유율'),small(whole?'전체 증감':'1위 제외 증감')));
      for (const item of filtered.slice(page*pageSize,(page+1)*pageSize)) {
        const g=item.g, cash=whole?item.amounts:item.rest;
        const row=button(null,'sf-grid sf-group',()=>{
          group=item;
          for (const r of rows.querySelectorAll('button')) r.setAttribute('aria-pressed',String(r===row));
          showGroup();
          if (matchMedia('(max-width:920px)').matches) jump(detail);
        });
        row.setAttribute('aria-pressed',String(item===group));
        row.append(box('',bold(g.label),small(g.members.length+'종목 · '+pct(g.breadth,0))),
          box('',bold(pct(g.share,2)),small(times(g.flow))),box('',bold(diff(cash),tone(cash)),status(g)));
        rows.append(row);
      }
    }
    function quote(c) {
      const s=stocks[c], g=group?.g, index=g?g.members.indexOf(c):-1;
      const btn=button(null,'sf-quote',()=>{showStock(c);jump(focus);});
      btn.dataset.stock=c;
      const name=(index>=0?num(index+1)+'위  ':'')+s.name;
      btn.append(line(bold(name),bold(num(s.price)+'원')),
        line(small(c+' · 5일 '+change(s.r5)),small('고점 차이 '+pct(s.gap,2))));
      return btn;
    }
    function more(title,items) {
      const d=el('details'), pool=box('sf-more');
      d.append(el('summary',title+' '+num(items.length)+'개'),pool);
      d.addEventListener('toggle',()=>{
        if (d.open && !pool.childElementCount) {
          pool.append(...items.map(quote));
          markStock();
        }
      });
      return d;
    }
    function showGroup() {
      const {g,amounts,rest}=group;
      const leader=g.members[0], hits=g.members.filter(matches);
      const head=line(status(g),button('그룹 목록 ↑','sf-back',()=>jump(list)));
      detail.replaceChildren(head,el('h3',g.label),
        el('p',g.members.length+'종목 · 최근 5일 일평균 '+won(doc.total*g.share)),
        box('sf-measures',box('',small('전체 증감'),bold(diff(amounts),tone(amounts))),
          box('',small('1위 제외 증감'),bold(diff(rest),tone(rest)))),
        line(small('시장 점유율'),bold(pct(g.base,2)+' → '+pct(g.share,2)+' · '+times(g.flow))),
        line(small('대금 1위 · '+stocks[g.largest].name),bold(pct(g.dominance))),
        line(small('1위 제외 후 점유율 배수 · 강세'),bold(times(g.exflow)+' · '+pct(g.exbreadth))));
      if (hits.length) {
        detail.append(el('h4','검색한 종목'),quote(hits[0]));
        if (hits.length>1) detail.append(more('추가 검색 결과',hits.slice(1)));
      }
      detail.append(line(el('h4','선도 순위 1위'),g.led?label('돌파와 동반 강세','sf-green'):
        label(stocks[leader].ran?'돌파 확인':'조건 대기')),quote(leader),
        line(el('h4','돌파 전 후보 '+g.ready.length+'개'),small('20일 고점에 가까운 순')));
      if (!g.ready.length) detail.append(el('p','고점에 가까운 미돌파 후보가 없습니다.'));
      for (const c of g.ready.slice(0,3)) detail.append(quote(c));
      if (g.ready.length>3) detail.append(more('추가 후보',g.ready.slice(3)));
      const others=g.members.slice(1).filter(c=>!g.ready.includes(c));
      if (others.length) detail.append(more('나머지 그룹 종목',others));
      showStock(hits[0] || g.ready[0] || leader);
    }
    function markStock() {
      for (const q of detail.querySelectorAll('button[data-stock]'))
        q.setAttribute('aria-pressed',String(q.dataset.stock===chosen));
    }
    function showStock(c) {
      chosen=c; markStock();
      const s=stocks[c], g=group?.g;
      const alt=!g ? null : g.members[0]===c ? g.ready[0] || g.members[1] : g.members[0];
      const comparison=alt?[s,stocks[alt]]:[s];
      const legend=box('sf-legend',bold('━ '+s.name,'sf-green'));
      if (alt) legend.append(bold('┅ '+stocks[alt].name,'sf-gold'));
      const left=box('',line(el('h3',s.name),small(s.market+' · '+c)),
        line(bold(num(s.price)+'원'),bold('5일 '+change(s.r5),tone(s.r5))),
        el('p','20일 고점 '+num(s.high)+'원 · 고점 차이 '+pct(s.gap,2)),
        el('p','5일 일평균 '+won(s.amt)+' · 직전 20일 대비 '+times(s.mult)),
        chart(comparison.map(x=>x.name),comparison.map(x=>x.series)),legend,
        small('최근 '+s.series.length+'거래일 · 첫날 종가를 100으로 환산'));
      const peers=box('sf-peers');
      for (const k of s.peers) {
        const other=stocks[k];
        const p=button(null,'',()=>{showStock(k); jump(focus);});
        p.append(bold(other.name),el('small',change(other.r5),tone(other.r5)));
        peers.append(p);
      }
      focus.hidden=false;
      focus.replaceChildren(left,box('',line(el('h3','동조 종목 '+s.peers.length+'개'),small('5일 등락률')),
        el('p','시장 영향을 뺀 뒤 가격 흐름이 비슷한 종목입니다. 종목을 누르면 차트가 바뀝니다.'),peers,
        button('그룹으로 ↑','sf-return',()=>jump(detail))));
    }
    refresh();
    search.addEventListener('input',refresh);
    sort.addEventListener('change',refresh);
    root.append(overview,box('sf-tools',tabs,search),source,facts,box('sf-columns',list,detail),focus,help);
  }
  window.EngiSectorDisplay=Object.freeze({render,clear});
})();
