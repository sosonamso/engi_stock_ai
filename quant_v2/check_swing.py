"""Local-only tests with a generated key and fictional holdings."""
import datetime as dt
from pathlib import Path
import json, shutil, tempfile
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
import swing_scores as s
import chart_data as chart
import forward as f
from test_b_tracking import sample_history

def main():
    secret=rsa.generate_private_key(65537,3072)
    days=sample_history(timely=True)
    a=days[-1]
    a['timely']=True
    stocks={}
    for j,item in enumerate(a['stocks']):
        score=[44+j,-.61+j*.15,42.2,811,147,8]
        stocks[item['code']]=[item['close'],[j+1,score,.08],[20,[60]], [item['close']]*22]
    stocks['991234']=[9100,[53,[39,-1,42,352,78,0],.08],[29,[65]],[9100]*22]
    payload=dict(date=a['date'],latest=a,dates=[x['date'] for x in days[-22:]],stocks=stocks,checks={},breadth=[31,38,42,53,51,55,61,71,65,66])
    def encode():
        return json.dumps(dict(date=a['date'],version=s.VERSION,packet=s.seal(payload,secret.public_key())))
    raw=encode()
    def paper_data():
        mock=f.new()
        hints={v['code']:dict(vol=2,pivot=.01,trend=True,rankPrev=i+6) for i,v in enumerate(a['stocks'])}
        mock.update(start=a['entry'],next=dict(a,primary=a['stocks'],gate=not a['allow'],hints=hints,
            watch=[dict(a['stocks'][0],rank=1,old=93,score=44)],weak=True,oversold=False,
            oldAbove=372,oldTotal=523,count=1,stamp='20261214074000'))
        mock.update(trio=f.account(),vStart=a['entry'],vWins=1,vProfit=200,vTrades=1)
        mock['next'].update(vGate=False,vcp=[dict(a['stocks'][0],rank=1,vol=2,pivot=.03)])
        return json.dumps(dict(date=a['date'],version=f.VERSION,packet=s.seal(mock,secret.public_key(),size=f.SIZE,aad=f.AAD)))
    pairs={code:[[q[0]]*119,[[q[0],q[0],q[0],q[0],100,None,0,q[1][1][0],q[1][0],1]]*60] for code,q in stocks.items()}
    pairs[a['stocks'][1]['code']][1][-2]=[100,100,100,100,100,None,None,None,3,0]
    candles=dict(date=a['date'],days=[x['date'] for x in days[-60:]],stocks=pairs)
    encrypted=json.dumps(dict(version=chart.VERSION,date=a['date'],packet=s.seal(candles,secret.public_key(),size=chart.SIZE,aad=chart.AAD)))
    errors=[]
    with tempfile.TemporaryDirectory() as tmp,sync_playwright() as pw:
        k=Path(tmp)/'demo.key'
        k.write_bytes(secret.private_bytes(serialization.Encoding.DER,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        browser=pw.chromium.launch(executable_path=shutil.which('chromium') or shutil.which('google-chrome'),args=['--no-sandbox'])
        ctx=browser.new_context(has_touch=True,viewport={'width':1360,'height':940},locale='ko-KR',timezone_id='Asia/Seoul')
        def serve(route):
            req=route.request
            u=urlparse(req.url)
            assert req.method=='GET'
            if u.path.endswith('/swing-latest.json'):
                if raw:route.fulfill(body=raw,content_type='application/json',headers={'Access-Control-Allow-Origin':'*'})
                else:route.abort()
            elif u.path.endswith('/forward-latest.json'):
                route.fulfill(body=paper_data(),content_type='application/json',headers={'Access-Control-Allow-Origin':'*'})
            elif u.path.endswith('/chart-latest.json'):
                route.fulfill(body=encrypted,content_type='application/json',headers={'Access-Control-Allow-Origin':'*'})
            elif u.path[1:] in ('candles.js','compare-history.js','compare-ranges.js','compare.css','compare.js','swing.css','swing.js','swing.html','index.html','b.html','b-route.js'):
                route.fulfill(path=u.path[1:])
            else:route.abort()
        ctx.route('**/*',serve)
        p=ctx.new_page()
        p.set_default_timeout(5000)
        p.set_default_navigation_timeout(20000)
        p.on('pageerror',lambda err:errors.append(str(err)))
        p.clock.set_fixed_time(dt.datetime.fromisoformat('2026-12-14T08:00:00+09:00'))
        for path in ['index.html','b.html']:
            p.goto('https://test.invalid/'+path,wait_until='commit')
            p.wait_for_url('**/swing.html?v=8')
        p.click('#example')
        expect(p.locator('#rows button')).to_have_count(10)
        expect(p.locator('#mRows .mPick')).to_have_count(2)
        p.locator('#mRows .mRegister').first.click()
        expect(p.locator('#model')).to_have_value('M60')
        p.fill('#cost','10000')
        expect(p.locator('#line')).to_have_value('9000')
        p.click('#cancel')
        p.locator('#mRows .mChart').first.click()
        expect(p.locator('#chartPosition')).to_contain_text('M 1 / 2')
        p.click('#closeChart')
        expect(p.locator('#vPicks button')).to_have_count(2)
        p.locator('#vPicks button').first.click()
        expect(p.locator('#toPlan')).to_be_hidden()
        p.click('#nextChart')
        expect(p.locator('#chartPosition')).to_contain_text('VCP 2 / 2')
        p.click('#closeChart')
        p.click('#paperToggle')
        p.set_viewport_size(dict(width=390,height=870))
        p.locator('#pulse').evaluate('el=>el.scrollIntoView()')
        p.screenshot(path='/tmp/trio.png')
        p.click('#paperToggle')
        p.set_viewport_size(dict(width=1360,height=940))
        p.screenshot(path='/tmp/swing-demo.png',full_page=True)
        p.click('#tryWait')
        expect(p.locator('#badge')).to_have_text('관망')
        expect(p.locator('#qty')).to_have_text('—')
        expect(p.locator('#alertName')).to_have_text('시장 과매도 경보')
        expect(p.locator('#paperPicks button')).to_have_count(2)
        p.locator('#paperPicks button').first.click()
        expect(p.locator('#toPlan')).to_be_hidden()
        p.click('#nextChart')
        expect(p.locator('#nextChart')).to_be_disabled()
        p.click('#closeChart')
        p.click('#paperToggle')
        expect(p.locator('#paperLog')).to_be_visible()
        p.click('#paperToggle')
        p.set_viewport_size(dict(width=390,height=850))
        p.locator('#pulse').evaluate('el=>el.scrollIntoView()')
        p.screenshot(path='/tmp/forward-demo.png')
        p.click('[data-filter="focus"]')
        assert 0<p.locator('#rows button').count()==p.locator('#rows .watchFlag').count()<10
        p.click('[data-filter="all"]')
        p.screenshot(path='/tmp/swing-wait.png',full_page=True)
        p.click('#tryWait')
        for width in [320,375,390,768,962,1150]:
            p.set_viewport_size(dict(width=width,height=850))
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
            if width==390:p.screenshot(path='/tmp/swing-mobile.png')
        p.set_viewport_size(dict(width=390,height=870))
        p.locator('#rows button').first.click()
        expect(p.locator('#chartBody')).to_be_visible()
        p.screenshot(path='/tmp/candle.png')
        for width in [320,375,390,768]:
            p.set_viewport_size(dict(width=width,height=850))
            assert p.locator('#chart').evaluate('el=>el.scrollWidth<=el.clientWidth'),width
        p.set_viewport_size(dict(width=390,height=870))
        dev=ctx.new_cdp_session(p)
        def slide(xs):
            box=p.locator('#candles').bounding_box()
            for j,x in enumerate(xs):
                dev.send('Input.dispatchTouchEvent',dict(type='touchStart' if j==0 else 'touchMove',
                    touchPoints=[dict(x=box['x']+x,y=box['y']+100)]))
            dev.send('Input.dispatchTouchEvent',dict(type='touchEnd',touchPoints=[]))
        expect(p.locator('#prevChart')).to_be_disabled()
        slide([280,210,115,50])
        expect(p.locator('#chartName')).to_contain_text('모의에너지')
        slide([50,120,180,270])
        expect(p.locator('#chartName')).to_contain_text('가상테크')
        p.click('#days20')
        p.locator('#candles').press('ArrowLeft')
        expect(p.locator('#quote')).to_contain_text('12.11')
        p.click('#closeChart')
        p.click('#exit')
        p.check('#saveKey')
        p.set_input_files('#keyFile',k)
        expect(p.locator('#badge')).to_have_text('매수 검토')
        expect(p.locator('#paperState')).to_contain_text('07:40 저장')
        expect(p.locator('#rows .watchFlag')).to_have_count(10)
        expect(p.locator('#vBadge')).to_have_text('관찰만')
        expect(p.locator('#paperLog')).to_contain_text('VCP 실현손익')
        ctx.grant_permissions(['clipboard-read','clipboard-write'])
        p.click('#links button')
        assert p.evaluate('navigator.clipboard.readText()')==a['stocks'][0]['code']
        assert p.locator('#links a').get_attribute('href').endswith('KRX:'+a['stocks'][0]['code'])
        p.add_init_script("Object.defineProperty(navigator,'userAgent',{value:'Mozilla/5.0 (Linux; Android 14)'})")
        p.reload()
        app=p.locator('#links .namuh')
        expect(app).to_be_visible()
        assert app.get_attribute('href').startswith('intent://#Intent;scheme=txsmart;package=com.wooriwm.txsmart;')
        p.locator('#rows button').nth(1).click()
        # Match the chart download deadline for the full padded test packet.
        expect(p.locator('#dailyValues')).to_contain_text('점수 45',timeout=30000)
        expect(p.locator('#dailyValues')).to_contain_text('외국인 —')
        expect(p.locator('#signalDay')).to_contain_text('B 2위')
        p.locator('#candles').press('ArrowLeft')
        expect(p.locator('#signalDay')).to_contain_text('유사 표본 부족')
        expect(p.locator('#guide')).to_be_hidden()
        p.click('#toPlan')
        # Chromium on Linux has no Android intent handler. Substitute an in-page target.
        app.evaluate("el=>el.href='#launch-test'")
        app.click()
        p.wait_for_url('**#launch-test')
        p.wait_for_function("async code=>await navigator.clipboard.readText()===code",arg=a['stocks'][1]['code'])
        p.locator('#rows button').first.click()
        p.click('#closeChart')
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
        p.fill('#capital','10000000')
        p.fill('#cash','2000000')
        p.fill('#open','10000')
        expect(p.locator('#qty')).to_have_text('62주')
        p.fill('#open','999999')
        expect(p.locator('#qty')).to_have_text('—')
        p.click('#bookTab');p.click('#add')
        for field,v in dict(code='991234',name='가상보유주',bought='2026-12-10',cost='10000',shares='10',line='9200').items():
            p.fill('#'+field,v)
        p.click('#saveTrade')
        expect(p.locator('#holdings')).to_contain_text('손절선 이하')
        a.update(above=240,allow=False)
        raw=encode()
        p.reload()
        expect(p.locator('#badge')).to_have_text('관망')
        expect(p.locator('#qty')).to_have_text('—')
        expect(p.locator('#paperPicks button')).to_have_count(1)
        p.click('#bookTab')
        expect(p.locator('#holdings')).to_contain_text('손절선 이하')
        expect(p.locator('#holdings .namuh')).to_be_visible()
        assert p.locator('#holdings a[target]').get_attribute('href').endswith('KRX:991234')
        p.locator('#holdings button').first.click()
        expect(p.locator('#guide')).to_contain_text('매수가 10,000')
        expect(p.locator('#guide')).to_contain_text('손절 9,200')
        p.click('#closeChart')
        a.update(above=346,allow=True)
        raw=encode()
        expect(p.locator('#holdings')).to_contain_text('53위')
        p.get_by_text('매도 기록',exact=True).click()
        p.fill('#soldQty','10')
        p.fill('#soldPrice','9300')
        p.click('#saveTrade')
        expect(p.locator('#bookCount')).to_have_text('0')
        expect(p.locator('#sold')).to_contain_text('-7,000원')
        p.clock.set_fixed_time(dt.datetime.fromisoformat('2026-12-14T09:00:00+09:00'))
        p.reload()
        expect(p.locator('#badge')).to_have_text('시가 지남')
        p.clock.set_fixed_time(dt.datetime.fromisoformat('2026-12-14T18:00:00+09:00'))
        p.reload()
        expect(p.locator('#badge')).to_have_text('확인 필요')
        raw=None
        p.click('#refresh')
        expect(p.locator('#badge')).to_have_text('확인 필요')
        assert not errors,errors
        print('PASS encrypted unlock, sizing, stale signal, holdings off-list, sale, local persistence, offline and mobile layout')
        browser.close()
if __name__=='__main__':main()
