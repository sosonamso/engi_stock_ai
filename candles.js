(() => {
  'use strict';
  const $=id=>document.getElementById(id), dialog=$('chart'),canvas=$('candles');
  const ctx=canvas.getContext('2d'),periods=[5,10,20,60,120];
  const red='#ff7886',blue='#69aaff',mint='#68e4bf',gold='#fece72',sub='#a0afc2';
  const fmt=v=>v==null?'—':Math.round(v).toLocaleString('ko-KR');
  const date=d=>d.slice(4,6)+'.'+d.slice(6);
  const text=(id,v)=>$(id).textContent=v;
  let ticket=0,days,rows,means,levels,held,index,start,span=60,step;
  const buttons=periods.map(n=>{
    const b=document.createElement('button');
    b.textContent=n+'일';b.setAttribute('aria-pressed','true');
    b.onclick=()=>{b.setAttribute('aria-pressed',b.getAttribute('aria-pressed')!=='true');draw()};
    $('averages').append(b);
    return b;
  });
  const line=(x,y,a,b,color,width=1)=>{
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.stroke();
  };
  function label(s,x,y,color=sub,align='left'){
    ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(s,x,y);
  }
  function chips(id,items){
    $(id).replaceChildren(...items.map(v=>{const s=document.createElement('span');s.textContent=v;return s}));
  }
  function draw(){
    if(!dialog.open||$('chartBody').hidden)return;
    const w=canvas.clientWidth,h=canvas.clientHeight,r=Math.min(devicePixelRatio,3);
    if(!w)return;
    canvas.width=w*r;canvas.height=h*r;ctx.scale(r,r);ctx.font='11px system-ui,sans-serif';
    const right=w-61,visible=rows.slice(start);
    step=right/visible.length;
    const X=i=>(i-start+.5)*step;
    const prices=visible.flatMap(a=>[a[1],a[2]]).concat(levels);
    const active=buttons.map(b=>b.getAttribute('aria-pressed')==='true');
    means.forEach((m,j)=>{if(active[j])prices.push(...m.slice(start).filter(Number.isFinite))});
    const low=Math.min(...prices),high=Math.max(...prices),range=Math.max(high-low,1);
    const Y=v=>180-(v-low)*165/range;
    const vmax=Math.max(1,...visible.map(a=>a[4]));
    const fmax=Math.max(1,...visible.flatMap(a=>[Math.abs(a[5]),Math.abs(a[6])]));
    for(let j=0;j<5;j++){
      const v=low+range*j/4;
      line(0,Y(v),right,Y(v),'#243141');label(fmt(v),w,Y(v)+4,sub,'right');
    }
    for(const y of [197,250,287,324,378])line(0,y,right,y,'#273548');
    label('거래량',w,222,sub,'right');label('외국인',w,279,mint,'right');label('기관',w,302,gold,'right');
    label('점수',w,351,sub,'right');
    const bw=Math.max(1,step*.66);
    for(let i=start;i<rows.length;i++){
      const [o,h,l,c,v,f,g]=rows[i],x=X(i),color=c>=o?red:blue;
      line(x,Y(l),x,Y(h),color);
      ctx.fillStyle=color;ctx.fillRect(x-bw/2,Y(Math.max(c,o)),bw,Math.max(1,Math.abs(Y(o)-Y(c))));
      ctx.globalAlpha=.72;ctx.fillRect(x-bw/2,249,bw,-48*v/vmax);ctx.globalAlpha=1;
      [f,g].forEach((value,j)=>{
        if(value==null)return;
        ctx.fillStyle=j?gold:mint;
        ctx.fillRect(x+(j-1)*bw/2,287,bw/2,-34*value/fmax);
      });
    }
    function trace(values,y,color){
      let prev;
      for(let i=start;i<rows.length;i++){
        const v=values[i];
        if(v==null){prev=null;continue}
        if(prev!=null)line(X(i-1),y(prev),X(i),y(v),color,1.4);
        else{ctx.fillStyle=color;ctx.fillRect(X(i)-1,y(v)-1,2,2)}
        prev=v;
      }
    }
    means.forEach((m,j)=>{if(active[j])trace(m,Y,getComputedStyle(buttons[j]).color)});
    const scoreY=v=>375-v*.48;
    line(0,scoreY(50),right,scoreY(50),'#233948');
    trace(rows.map(a=>a[7]),scoreY,'#bfafff');
    ctx.setLineDash([4,4]);
    if(index===days.length-1)levels.forEach((v,j)=>line(0,Y(v),right,Y(v),['#eef5ff',blue,red][j]));
    line(X(index),4,X(index),378,'#b5ccdd');ctx.setLineDash([]);
    label(date(days[start]),0,392);
    if(start<days.length-1)label(date(days.at(-1)),right,392,sub,'right');
    const [o,hp,l,c,v,f,g,score]=rows[index];
    ctx.fillStyle=c>=o?red:blue;ctx.beginPath();ctx.arc(X(index),Y(c),3,0,2*Math.PI);ctx.fill();
    text('quote',date(days[index])+'  '+fmt(c)+'원');
    text('ohlc','시 '+fmt(o)+'   고 '+fmt(hp)+'   저 '+fmt(l)+'   종 '+fmt(c));
    chips('dailyValues',['거래량 '+fmt(v),'외국인 '+fmt(f),'기관 '+fmt(g),'점수 '+fmt(score)]);
    const [, , , , , , , ,rank,allowed]=rows[index];
    const msg=rank>0?'B '+rank+'위'+(score==null?' · 유사 표본 부족':''):
      ({0:'적격 대상 제외','-1':'거래대금 미달','-2':'연속 252일 미만','-3':'보통주 대상 제외'})[rank];
    text('signalDay',msg?date(days[index])+' · '+msg+' · '+(allowed?'시장 조건 충족':'시장 관망'):'');
    $('guide').hidden=index!==days.length-1||!levels.length;
    buttons.forEach((b,j)=>b.textContent=periods[j]+'일\n'+fmt(means[j][index]));
  }
  function range(n){
    span=n;start=Math.max(0,rows.length-n);index=rows.length-1;
    for(const x of [20,60])$('days'+x).setAttribute('aria-pressed',n===x);
    draw();
  }
  $('days20').onclick=()=>range(20);$('days60').onclick=()=>range(60);
  function move(i){index=Math.max(start,Math.min(rows.length-1,i));draw()}
  function pick(e){move(start+Math.floor((e.clientX-canvas.getBoundingClientRect().left)/step))}
  let drag;
  dialog.addEventListener('pointerdown',e=>{
    if(!e.isPrimary){drag=null;return}
    if(e.button!==0||e.target.closest('button,a')||e.target===dialog)return;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,t:e.timeStamp,plot:e.target===canvas};
    e.target.setPointerCapture(e.pointerId);
    if(drag.plot&&e.pointerType==='mouse')pick(e);
  });
  dialog.addEventListener('pointermove',e=>{
    if(!drag){
      if(e.target===canvas&&e.pointerType==='mouse'&&!e.buttons)pick(e);
      return;
    }
    if(e.pointerId!==drag.id)return;
    if(!drag.swipe&&Math.abs(e.clientX-drag.x)>12&&e.timeStamp-drag.t<360)drag.swipe=true;
    if(drag.plot&&!drag.swipe)pick(e);
  });
  dialog.addEventListener('pointerup',e=>{
    if(!drag||e.pointerId!==drag.id)return;
    const d=drag;drag=null;
    const dx=e.clientX-d.x,dy=e.clientY-d.y;
    if((d.swipe||e.timeStamp-d.t<360)&&Math.abs(dx)>=48&&Math.abs(dx)>1.5*Math.abs(dy)&&!$('pager').hidden){
      $(dx<0?'nextChart':'prevChart').click();
    }else if(d.plot)pick(e);
  });
  dialog.addEventListener('pointercancel',()=>drag=null);
  dialog.addEventListener('close',()=>drag=null);
  canvas.onkeydown=e=>{
    if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();move(index+(e.key==='ArrowLeft'?-1:1))}
  };
  new ResizeObserver(draw).observe(canvas);
  $('closeChart').onclick=()=>dialog.close();
  window.candles={
    begin(s,date,demo,book){
      text('chartName',s.name+' · 일봉');
      text('chartDate',(demo?'연습용 가상 데이터 · ':s.code+' · ')+date+' 기준');
      text('chartMsg','암호화된 차트 불러오는 중…');
      $('chartBody').hidden=true;$('toPlan').hidden=book;
      if(!dialog.open)dialog.showModal();
      dialog.scrollTop=0;
      return ++ticket;
    },
    failed(id){
      if(id!==ticket)return;
      $('chartBody').hidden=true;
      text('chartMsg','일치하는 기준일의 차트를 불러오지 못했습니다. 잠시 후 다시 열어 주세요.');
    },
    show(id,chart,lines,isHeld){
      if(id!==ticket||!dialog.open)return;
      const [dates,prior,bars]=chart;
      if(!bars.length||bars.length!==dates.length)throw Error();
      days=dates;rows=bars;levels=lines;held=isHeld;
      const closes=prior.concat(rows.map(a=>a[3]));
      means=periods.map(n=>rows.map((a,i)=>{
        const end=prior.length+i+1;
        return end<n?null:closes.slice(end-n,end).reduce((v,k)=>v+k,0)/n;
      }));
      chips('guide',levels.map((v,i)=>[held?'매수가':'예상 진입','손절','익절'][i]+' '+fmt(v)));
      text('chartMsg',bars.length<60?'연속 시세 '+bars.length+'거래일만 표시합니다.':'');
      $('chartBody').hidden=false;range(span);
    },
    sample(s,score){
      const dates=[],closes=[],bars=[];
      for(let t=Date.UTC(2026,11,14);dates.length<179;t-=86400000){
        const d=new Date(t);if(d.getUTCDay()%6)dates.unshift(d.toISOString().slice(0,10).replaceAll('-',''));
      }
      for(let i=-178;i<=0;i++){
        const c=Math.round(s.close*(1+i*.001+.036*Math.sin(i/4)+.011*Math.sin(2*i)));
        const o=Math.round((closes.at(-1)||c)*(1+.013*Math.cos(i*7)));
        closes.push(c);
        if(i>=-59)bars.push([o,Math.ceil(Math.max(o,c)*1.014),Math.floor(Math.min(o,c)*.987),c,
          Math.round(110000+80000*Math.sin(i*4)),Math.round(22200*Math.cos(i)),Math.round(11000*Math.sin(i*5)),Math.round(score+10*Math.sin(i/3))]);
      }
      return [dates.slice(-60),closes.slice(0,-60),bars];
    }
  };
})();
