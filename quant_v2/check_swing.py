"""Local-only tests with a generated key and fictional holdings."""
import datetime as dt
from pathlib import Path
import json, shutil, tempfile
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
import swing_scores as s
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
    errors=[]
    with tempfile.TemporaryDirectory() as tmp,sync_playwright() as pw:
        k=Path(tmp)/'demo.key'
        k.write_bytes(secret.private_bytes(serialization.Encoding.DER,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        browser=pw.chromium.launch(executable_path=shutil.which('chromium') or shutil.which('google-chrome'),args=['--no-sandbox'])
        ctx=browser.new_context(viewport={'width':1360,'height':940},locale='ko-KR',timezone_id='Asia/Seoul')
        def serve(route):
            req=route.request
            u=urlparse(req.url)
            assert req.method=='GET'
            if u.path.endswith('/swing-latest.json'):
                if raw:route.fulfill(body=raw,content_type='application/json',headers={'Access-Control-Allow-Origin':'*'})
                else:route.abort()
            elif u.path[1:] in ('swing.css','swing.js','swing.html','index.html','b.html','b-route.js'):
                route.fulfill(path=u.path[1:])
            else:route.abort()
        ctx.route('**/*',serve)
        p=ctx.new_page()
        p.set_default_timeout(5000)
        p.on('pageerror',lambda err:errors.append(str(err)))
        p.clock.set_fixed_time(dt.datetime.fromisoformat('2026-12-14T08:00:00+09:00'))
        for path in ['index.html','b.html']:
            p.goto('https://test.invalid/'+path,wait_until='commit')
            p.wait_for_url('**/swing.html?v=2')
        p.click('#example')
        expect(p.locator('#rows button')).to_have_count(10)
        p.screenshot(path='/tmp/swing-demo.png',full_page=True)
        p.click('#tryWait')
        expect(p.locator('#badge')).to_have_text('관망')
        expect(p.locator('#qty')).to_have_text('—')
        p.screenshot(path='/tmp/swing-wait.png',full_page=True)
        p.click('#tryWait')
        for width in [320,375,390,768,962,1150]:
            p.set_viewport_size(dict(width=width,height=850))
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
            if width==390:p.screenshot(path='/tmp/swing-mobile.png')
        p.click('#exit')
        p.check('#saveKey')
        p.set_input_files('#keyFile',k)
        expect(p.locator('#badge')).to_have_text('매수 검토')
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
        # Chromium on Linux has no Android intent handler. Substitute an in-page target.
        app.evaluate("el=>el.href='#launch-test'")
        app.click()
        p.wait_for_url('**#launch-test')
        p.wait_for_function("async code=>await navigator.clipboard.readText()===code",arg=a['stocks'][1]['code'])
        p.locator('#rows button').first.click()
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
        p.click('#bookTab')
        expect(p.locator('#holdings')).to_contain_text('손절선 이하')
        expect(p.locator('#holdings .namuh')).to_be_visible()
        assert p.locator('#holdings a[target]').get_attribute('href').endswith('KRX:991234')
        a.update(above=346,allow=True)
        raw=encode()
        expect(p.locator('#holdings')).to_contain_text('53위')
        p.get_by_text('전량 매도 기록',exact=True).click()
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
