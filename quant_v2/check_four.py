"""Headless browser test. All inputs are local, invented and sealed with a throwaway key."""
import copy
import datetime as dt
import json
import os
from pathlib import Path
import shutil
from urllib.parse import urlparse

from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
from playwright.sync_api import sync_playwright, expect
import four
import forward
import swing_scores as scores
from test_b_tracking import sample_history
from test_four import forecasts

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = {'candles.js','compare-history.js','compare-ranges.js','compare.css','compare.js','swing.css','swing.js','swing.html'}


def encode(mock, private, day, paper=False):
    options=dict(size=forward.SIZE,aad=forward.AAD) if paper else {}
    return json.dumps(dict(date=day,version=mock['version'],recipient='b'*64,
                           packet=scores.seal(mock,private.public_key(),**options)))


def feeds(private, state):
    days=sample_history(timely=True)
    a=days[-1]
    a['timely']=True
    allow=state!='wait'
    a.update(allow=allow,above=346 if allow else 240)
    stocks,prices,hints={},{},{}
    codes=[]
    for i,s in enumerate(a['stocks']):
        code=s['code']
        codes.append(code)
        s['name']=['가상테크','가상에너지','모의바이오','테스트로봇','연습전기','가상소재',
                   '모의산업','연습반도체','가상제약','테스트기계'][i]
        s.update(previous=i+4,rank=i+1,stop=.12 if i in (1,8) else .08,
                 segment='1',adjClose=s['close'])
        stats=[55+i,.5,48,210,81,1]
        stocks[code]=[s['close'],[i+1,stats,s['stop']],[15,stats],[s['close']]*22]
        prices[forward.identity(s)]=('1',10000,10020,12000 if i%3==0 else 10600,9900,10000)
        hints[code]=dict(vol=1.3,pivot=-.05,trend=True,rankPrev=15)
    swing=dict(version=scores.VERSION,date=a['date'],latest=a,dates=[x['date'] for x in days[-22:]],
               stocks=stocks,checks={},breadth=[40,38,55,47,50,65,68,70,a['above']/a['total']*100])
    sig=dict(a,primary=a['stocks'],stamp='20261214065000',gate=not allow,hints=hints,
             watch=[],weak=True,oversold=False,oldAbove=372,oldTotal=523,count=0,vGate=False,vcp=[])
    payload=dict(forward.new(),version='engistock.forward.2',start=a['entry'],next=sig,
                 trio=forward.account(),vStart=a['entry'],vWins=0,vProfit=0,vTrades=0)
    atr=[.04]*10
    atr[1],atr[8]=.071,.065
    book=four.new()
    if state=='settled':
        prior=dict(sig,date='20261210',entry='20261211',stamp='20261211071500')
        book['next']=four.lock(prior,forecasts(),atr,dt.datetime(2026,12,11,8,tzinfo=four.b.collect.KST))
        book['start']='20261211'
        four.settle(book,'20261211',prices)
    else:
        book['start']=a['entry']
    book['next']=four.lock(sig,forecasts(),atr,dt.datetime(2026,12,14,9 if state=='late' else 8,tzinfo=four.b.collect.KST))
    if state=='receipt':
        book['next'].update(confirmed='20261214090001',timely=False,forecast={},plans={k:[] for k in four.NAMES})
    if state=='bad':
        book['next']['plans']['edge'].reverse()
    if state=='missing':
        payload['version']=forward.VERSION
    else:
        payload['comparison']=four.summary(book)
    return {'swing-latest.json':encode(swing,private,a['date']),
            'forward-latest.json':encode(payload,private,a['date'],True)}


def main():
    secret=rsa.generate_private_key(65537,3072)
    keydata=secret.private_bytes(serialization.Encoding.DER,serialization.PrivateFormat.PKCS8,serialization.NoEncryption())
    responses=feeds(secret,'pending')
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium') or shutil.which('google-chrome'),args=['--no-sandbox'])
        ctx=browser.new_context(has_touch=True,viewport={'width':390,'height':875},locale='ko-KR',timezone_id='Asia/Seoul')
        def serve(route):
            u=urlparse(route.request.url)
            name=u.path.split('/')[-1]
            if name in responses:
                route.fulfill(body=responses[name],content_type='application/json',headers={'Access-Control-Allow-Origin':'*'})
            elif name in PUBLIC and u.hostname=='test.invalid':
                route.fulfill(path=ROOT/name)
            else:
                route.abort()
        ctx.route('**/*',serve)
        p=ctx.new_page()
        p.set_default_timeout(7000)
        p.set_default_navigation_timeout(20000)
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.clock.set_fixed_time(dt.datetime.fromisoformat('2026-12-14T08:10:00+09:00'))
        get=p.locator
        output=os.environ.get('FOUR_TEST_SHOTS')
        def check(width):
            p.set_viewport_size(dict(width=width,height=875))
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
        def shot(name,selector=None):
            if output:
                opts=dict(path=str(Path(output)/(name+'.png')))
                if selector:get(selector).screenshot(**opts)
                else:p.screenshot(**opts)
        def historical():
            expect(get('#fcResults button')).to_have_count(5)
            expect(get('#fcResults')).to_contain_text('20.57%')
            expect(get('#fcResults')).to_contain_text('15.71%')
            expect(get('#fcInsight')).to_contain_text('552건')
            expect(get('#fcWindows')).to_contain_text('12개월 운용한 48개 구간')
            expect(get('#fcWindows .fc-range-row')).to_have_count(6)
            for span,number in [('1',59),('3',57),('6',54),('24',36),('12',48)]:
                p.select_option('#fcWindows select',span)
                expect(get('#fcWindows')).to_contain_text(span+'개월 운용한 '+str(number)+'개 구간')
            for width in (320,360,390,540,720,960,1051,1260):check(width)
            shot('research-desktop','#comparePast')
            p.locator('#fcContrast input').press('Home')
            expect(get('#fcContrast .fc-legend')).to_contain_text('기존 B 0.00%')
            p.locator('#fcContrast input').press('End')
            expect(get('#fcContrast .fc-legend')).to_contain_text('+152.12%')
            for v,value in [('hard','9.65%'),('late','13.75%'),('cost','16.16%'),('mature','17.82%')]:
                p.select_option('#fcScenario',v)
                expect(get('#fcResults')).to_contain_text(value)
                expect(get('#fcWindows')).to_be_hidden()
            p.select_option('#fcWindow','full')
            expect(get('#fcResults')).to_contain_text('22.32%')
            expect(get('#fcWindows')).to_contain_text('12개월 운용한 84개 구간')
            p.click('#fcWindows [data-account="lstm"]')
            expect(get('#fcWindows .fc-range-extra')).to_contain_text('낙폭이 작은 구간은 82개')
            expect(get('#fcResults [data-account="lstm"]')).to_have_attribute('aria-pressed','true')
            expect(get('#fcContrast')).to_contain_text('LSTM')
            expect(get('#fcContrast svg path[data-line]')).to_have_count(2)
            p.select_option('#fcWindow','2020')
            expect(get('#fcInsight')).to_contain_text('21건')
            expect(get('#fcInsight')).to_contain_text('100.00%')
            p.select_option('#fcWindow','main')
            p.click('#fcResults [data-account="base"]')
            expect(get('#fcContrast svg path[data-line]')).to_have_count(5)
            p.click('#fcResults [data-account="trim"]')
            check(390)
            expect(get('#fcResults .fc-extra').first).to_contain_text('노출 68.14%')
            p.select_option('#fcWindows select','6')
            get('#fcWindows [data-account="mlp"]').tap()
            expect(get('#fcWindows .fc-range-extra')).to_contain_text('MLP · 6개월 결과')
            get('#fcWindows [data-account="trim"]').tap()
            p.select_option('#fcWindows select','12')
            expect(get('#fcWindows .fc-range-extra')).to_contain_text('낙폭이 작은 구간은 48개')
            shot('research-mobile','#comparePast')
        p.goto('https://test.invalid/swing.html?v=8#research')
        expect(get('#gate')).to_be_visible()
        expect(get('#comparePast')).to_be_visible()
        historical()
        p.goto('https://test.invalid/swing.html?v=8')
        p.click('#example')
        p.click('#comparePeek')
        expect(get('#compareToday button.fc-candidate')).to_have_count(10)
        expect(get('#compareToday')).to_contain_text('LSTM만 통과')
        for width in (320,360,390,768,1051,1300):check(width)
        shot('daily-desktop','#compareView')
        check(390)
        get('#dashboardTabs').evaluate('x=>x.scrollIntoView()')
        shot('daily-mobile')
        p.click('[data-order="edge"]')
        p.locator('button.fc-candidate').first.click()
        expect(get('#chartName')).to_contain_text('가상테크')
        p.click('#nextChart')
        expect(get('#chartName')).to_contain_text('연습정밀')
        p.click('#toPlan')
        expect(get('#company')).to_have_text('연습정밀')
        expect(get('#picksView')).to_be_visible()
        p.click('#compareTab')
        p.click('#tryWait')
        expect(get('button.fc-candidate')).to_have_count(0)
        expect(get('#compareToday')).to_contain_text('모두 관망')
        p.click('[data-four="paper"]')
        expect(get('#comparePaper')).to_contain_text('첫 종가')
        p.click('[data-four="past"]')
        expect(get('#fcResults')).to_contain_text('20.57%')
        p.click('#exit')
        p.wait_for_load_state()
        p.check('#saveKey')
        p.set_input_files('#keyFile',{'name':'demo.key','mimeType':'application/octet-stream','buffer':keydata})
        expect(get('#board')).to_be_visible()
        p.click('#compareTab')
        p.click('[data-four="today"]')
        expect(get('#compareToday')).to_contain_text('MLP만 통과')
        expect(get('#compareToday')).to_contain_text('08:00 KST')
        p.click('#picksTab')
        expect(get('#rows .fc-hot')).to_have_count(2)
        expect(get('#rows .fc-rank')).to_have_count(5)
        p.locator('#rows button').nth(1).click()
        p.click('#closeChart')
        p.fill('#capital','10000000')
        p.fill('#cash','2000000')
        p.fill('#open','10000')
        p.select_option('#risk','0')
        expect(get('#qty')).to_have_text('100주')
        expect(get('#trimQty')).to_contain_text('50주')
        p.click('#comparePlan')
        for state in ['bad','missing','late','receipt','wait','settled']:
            responses=feeds(secret,state)
            p.reload()
            expect(get('#board')).to_be_visible()
            expect(get('#compareToday')).to_be_visible()
            expect(get('#paperState')).to_contain_text('06:50')
            if state in ('bad','missing'):
                expect(get('#compareToday')).to_contain_text('확인 중')
            elif state in ('late','receipt'):expect(get('#compareToday')).to_contain_text('모두 제외')
            elif state=='wait':expect(get('#compareToday')).to_contain_text('모두 관망')
            if state!='settled':
                expect(get('#compareToday button.fc-candidate')).to_have_count(0)
                expect(get('#rows .fc-hot')).to_have_count(0)
        p.click('[data-four="paper"]')
        expect(get('#comparePaper')).to_contain_text('1거래일 경과')
        expect(get('#comparePaper')).to_contain_text('청산 4')
        for width in (320,375,390,720,970,1052,1240):check(width)
        shot('paper-desktop','#comparePaper')
        p.click('#comparePaper [data-account="base"]')
        p.click('#comparePaper .fc-live-detail details summary')
        expect(get('#comparePaper')).to_contain_text('익절')
        check(390)
        shot('paper-mobile','#comparePaper')
        p.clock.set_fixed_time(dt.datetime.fromisoformat('2026-12-14T09:00:00+09:00'))
        p.reload()
        p.click('[data-four="today"]')
        expect(get('#compareToday')).to_contain_text('시가가 지났습니다')
        expect(get('#rows .fc-hot')).to_have_count(0)
        p.clock.set_fixed_time(dt.datetime.fromisoformat('2026-12-14T18:00:00+09:00'))
        p.reload()
        expect(get('#compareToday')).to_contain_text('후보 표시 보류')
        expect(get('#compareToday button.fc-candidate')).to_have_count(0)
        assert not errors,errors
        browser.close()
        print('PASS four-way browser test: public, sealed, mobile, expiry, wait, estimates, chart, cash and exits')


if __name__=='__main__':
    main()
