'use strict';
// Run with node --test tests/pattern-view.test.cjs. All data and keys are ephemeral.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const crypto = require('node:crypto'), { gzipSync } = require('node:zlib');
const {setTimeout:sleep} = require('node:timers/promises');
const source = fs.readFileSync(path.join(__dirname,'../pattern-view.js'),'utf8');
const date = '20250103', recipient = 'example-recipient';
const version = 'engistock.pattern.1';
const stats = {signals:1,filled:1,tp:1,sl:0,timeout:0,expired:0,interrupted:0,blocked:0,
  waiting:0,holding:0,closed:1,win:1,payoff:null,net:.03};
function sample() {
  const common = {name:'가상기술',market:'KOSDAQ',code:'X00001',signal:date,pivot:110,
    pattern:'X9',sim:60,dual:75};
  return {version,date,scanned:100,watchCount:1,similarCount:1,overlapCount:1,
    firstLive:'20250101',preview:false,stats:{...stats},compare:{win:{...stats},dual:{...stats}},
    candidates:[{...common,lowPattern:'Y7',lowSim:82,close:102,edge:.1,delta:-.02,cash:.9,
      overlap:true,watch:true,similar:true,wId:'A1',lId:'D9',wDist:.451,earlyBear:null,
      bars:[['20250102',100,104,97,99,4200000],[date,99,104,97,102,3500000]]}],
    ledger:[{...common,signal:'20250101',entry:100,entryDate:'20250102',exit:103,exitDate:date,
      status:'tp',ret:.03,age:2,timely:true}]};
}
function seal(publicKey,data,aad='EngiStock/Pattern/1',size=524288) {
  const raw = Buffer.alloc(size), gz = gzipSync(JSON.stringify(data));
  raw.writeUInt32BE(gz.length); gz.copy(raw,4);
  const key = crypto.randomBytes(32), iv = crypto.randomBytes(12);
  const aes = crypto.createCipheriv('aes-256-gcm',key,iv);
  aes.setAAD(Buffer.from(aad));
  const wrap = crypto.publicEncrypt({key:publicKey,oaepHash:'sha256'},key);
  const packet = Buffer.concat([wrap,iv,aes.update(raw),aes.final(),aes.getAuthTag()]).toString('base64');
  return {version:data.version,date:data.date,recipient,packet};
}
class Element {
  constructor() {
    this.children=[]; this.textContent=''; this.attrs={}; this.handlers={};
    this.clientWidth=300; this.clientHeight=300;
  }
  find(text) {
    if (this.textContent===text) return this;
    for (const child of this.children) {
      const found = child.find(text);
      if (found) return found;
    }
  }
  getContext() {
    return {scale(){},beginPath(){},stroke(){},moveTo(){},lineTo(){},fillText(){},fillRect(){},setLineDash(){}};
  }
  addEventListener(type,fn) { this.handlers[type]=fn; }
  showModal() { this.open=true; }
  close() { this.open=false; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(k,v) { this.attrs[k]=v; }
  after() {}
  get firstChild() { return this.children[0]; }
  get text() { return [this.textContent,...this.children.map(c=>c.text)].join(' '); }
}
function mount(fetch) {
  const nodes = new Map();
  const id = k=>{ if (!nodes.has(k)) nodes.set(k,new Element()); return nodes.get(k); };
  const window = {addEventListener(){}};
  class ResizeObserver { observe() {} }
  const document = {getElementById:id,createElement:()=>new Element()};
  vm.runInNewContext(source,{window,document,fetch,crypto:crypto.webcrypto,
    Blob,TextEncoder,TextDecoder,DecompressionStream,AbortController,ResizeObserver,atob,setTimeout,clearTimeout});
  const view = window.EngiPattern;
  async function open(c) {
    view.update(c);
    for (let i=0;id('patternReload').disabled && i<200;i++) await sleep(10);
    assert.equal(id('patternReload').disabled,false);
    return id('patternNote').textContent;
  }
  return {view,open,id};
}
if (require.main === module) test('isolated encrypted report',async t=>{
  const keys = crypto.generateKeyPairSync('rsa',{modulusLength:3072});
  const key = await crypto.webcrypto.subtle.importKey('pkcs8',keys.privateKey.export({format:'der',type:'pkcs8'}),
    {name:'RSA-OAEP',hash:'SHA-256'},false,['unwrapKey']);
  const context = {date,key,recipient,demo:false,stale:false};
  const packet = seal(keys.publicKey,sample());
  await t.test('renders only while unlocked and never sends a symbol',async()=>{
    const requested=[];
    const {id,open,view} = mount(async url=>{requested.push(url);return Response.json(packet);});
    view.update({...context,demo:true,key:null});
    assert.equal(requested.length,0);
    assert.match(await open(context),/시세 기준일 일치/);
    assert.equal(requested.length,1);
    assert.doesNotMatch(requested[0],/X00001/);
    assert.match(id('patternRows').text,/가상기술/);
    assert.match(id('patternRows').text,/선정 방식별/);
    assert.match(id('patternRows').text,/\+3\.00%/);
    view.clear();
    assert.equal(id('patternRows').text,'');
    assert.equal(id('patternSummary').text,'');
  });
  await t.test('chart navigation, filters, stale warning, lock, and optional details',async()=>{
    const data = sample();
    Object.assign(data,{liquidLabel:'가상 거래대금',dropped:1});
    Object.assign(data.candidates[0],{liquid:true,earlyBear:false});
    const encrypted=seal(keys.publicKey,data);
    const {id,open,view}=mount(async()=>Response.json(encrypted));
    await open(context);
    const root=id('patternRows');
    assert.match(root.text,/가상 거래대금 이상/);
    root.find('공통 1').onclick();
    root.find('일봉 · 거래대금 보기').onclick();
    assert.equal(id('patternChart').open,true);
    assert.match(id('patternQuote').text,/2025.01.03/);
    id('patternCanvas').handlers.keydown({key:'ArrowLeft',preventDefault(){}});
    assert.match(id('patternQuote').text,/2025.01.02/);
    id('patternClose').onclick();
    assert.equal(id('patternChart').open,false);
    assert.equal(id('patternName').text,'');
    root.find('모의 성과 · 기록').onclick();
    assert.equal(root.children[1].hidden,true);
    assert.equal(root.children[2].hidden,false);
    view.update({...context,stale:true});
    assert.match(id('patternNote').text,/최신 시세 미확인/);
    root.find('후보 보기').onclick();
    root.find('일봉 · 거래대금 보기').onclick();
    view.clear();
    assert.equal(id('patternChart').open,false);
    assert.equal(id('patternQuote').text,'');
  });
  await t.test('a verified empty report is distinct from unavailable data',async()=>{
    const empty = {...sample(),watchCount:0,similarCount:0,overlapCount:0,candidates:[],preview:true};
    const {open,id} = mount(async()=>Response.json(seal(keys.publicKey,empty)));
    assert.match(await open(context),/시세 기준일 일치/);
    assert.match(id('patternSummary').text,/과거 기준일 재현/);
    assert.match(id('patternRows').text,/기록이 없습니다/);
  });
  const priceData = {...sample(),version:'engistock.pattern.2',dropped:3,
    shadow:[{market:'KOSPI',name:'가상가격',code:'Y00002',signal:date,close:98,pivot:100,pattern:'X7',
      sim:65,gap:.02,missing:2,bars:sample().candidates[0].bars}]};
  const pricePacket = seal(keys.publicKey,priceData);
  await t.test('v2 keeps price-only rows outside totals, charts and the ledger',async()=>{
    const {id,open} = mount(async()=>Response.json(pricePacket));
    assert.match(await open(context),/시세 기준일 일치/);
    const root=id('patternRows'), result=root.children[2].text, initial=id('patternSummary').text;
    assert.doesNotMatch(root.text,/가상가격/);
    root.find('가격만 참고 1').onclick();
    const choices=root.children[1];
    assert.match(choices.text,/거래대금 미확인 · 가격만 사용 · 모의 성과 제외/);
    assert.match(choices.text,/가상가격/);
    assert.match(choices.text,/고점까지 2.00%/);
    assert.match(choices.text,/거래대금 누락 2일/);
    assert.doesNotMatch(choices.text,/거래대금 비율|일봉 · 거래대금 보기|가상기술/);
    assert.equal(id('patternSummary').text,initial);
    assert.equal(root.children[2].text,result);
    assert.doesNotMatch(result,/가상가격/);
    root.find('전체 1').onclick();
    assert.doesNotMatch(choices.text,/가상가격|가격만 사용/);
  });
  const invalid = sample();
  invalid.candidates[0].bars[0][2]=70;
  for (const [name,bad] of Object.entries({
    innerVersion:{...pricePacket,version},outerVersion:{...packet,version:priceData.version},
    missingShadow:seal(keys.publicKey,{...priceData,shadow:undefined}),
    extraRows:seal(keys.publicKey,{...priceData,dropped:0}),
    duplicates:seal(keys.publicKey,{...priceData,shadow:[{...priceData.shadow[0],code:'X00001'}]}),
    unavailable:null,recipient:{...packet,recipient:'other'},date:{...packet,date:'20250102'},
    size:{...packet,packet:packet.packet.slice(4)},aad:seal(keys.publicKey,sample(),'EngiStock/Example/1'),
    invalidCandles:seal(keys.publicKey,invalid),wrongDate:{...seal(keys.publicKey,{...sample(),date:'20250102'}),date}
  })) {
    await t.test('rejects '+name,async()=>{
      const {id,open} = mount(async()=>bad?Response.json(bad):new Response('',{status:404}));
      assert.match(await open(context),/갱신 대기/);
      assert.equal(id('patternRows').text,'');
      assert.equal(id('patternSummary').text,'');
    });
  }
  await t.test('lock during a pending request discards late results',async()=>{
    let release;
    const {view,id} = mount(()=>new Promise(resolve=>{release=resolve;}));
    view.update(context);
    view.clear();
    release(Response.json(packet));
    await sleep(200);
    assert.equal(id('patternRows').text,'');
    assert.equal(id('patternNote').textContent,'');
  });
});
module.exports = {sample,seal};
