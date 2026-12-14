"""Offline browser smoke test with an ephemeral recipient and fictional stocks."""
from playwright.sync_api import sync_playwright
from pathlib import Path
from urllib.parse import urlparse
from datetime import datetime
import tempfile, secrets, shutil
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import b_web
tmp = tempfile.TemporaryDirectory()
r = Path(tmp.name)
private = rsa.generate_private_key(65537, 3072)
(r / 'demo.key').write_bytes(private.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
(r / 'wrong.key').write_bytes(secrets.token_bytes(1700))
sample = []
for n, date in enumerate(['20261204', '20261207', '20261208', '20261209', '20261210', '20261211']):
    stocks = [dict(name='TEST ' + str(i), code=str(990000 + i), market='KOSPI' if i < 4 else 'KOSDAQ', close=10000 + i * 50, change=0.012, week=-0.025, month=0.11, stop=0.08) for i in range(10)]
    sample.append(dict(date=date, entry=b_web.next_open(date), above=346 if n else 100, total=523, allow=n != 0, stocks=stocks))

def demo():
    obj = dict(days=sample, generated='2026-12-11T18:20:00+09:00', version=b_web.VERSION)
    return b_web.encode(dict(version=b_web.VERSION, date=sample[-1]['date'], packet=b_web.seal(obj, private.public_key())))
main = 'https://test.invalid/engi_stock_ai/'
body = demo()
mode = 'ok'
errors = []
requests = []

def serve(route):
    req = route.request
    p = urlparse(req.url)
    requests.append((p.hostname, p.path, req.method))
    if p.hostname == 'test.invalid' and p.path.startswith('/engi_stock_ai/'):
        name = p.path.split('/')[-1] or 'index.html'
        if name in ['b.js', 'index.html', 'b.css', 'b.html']:
            route.fulfill(path=name)
            return
    if p.hostname in ('raw.githubusercontent.com', 'api.github.com'):
        if p.path.endswith('/b-latest.json') and (mode == 'ok' or (mode == 'fallback' and p.hostname == 'api.github.com')):
            route.fulfill(body=body, headers={'Access-Control-Allow-Origin': '*'}, content_type='application/json')
            return
        elif p.path.endswith('.csv'):
            route.fulfill(body='ticker,name\n', headers={'Access-Control-Allow-Origin': '*'}, content_type='text/csv')
            return
    route.abort()

def overflow(page):
    return page.evaluate('document.documentElement.scrollWidth-window.innerWidth')

def check_width(page, n):
    assert overflow(page) <= 0, n

def maincheck(b):
    global mode, body
    context = b.new_context(viewport={'width': 390, 'height': 850}, locale='ko-KR', timezone_id='Asia/Seoul')
    context.route('**/*', serve)
    p = context.new_page()
    p.set_default_timeout(8500)
    p.on('pageerror', lambda error: errors.append(str(error)))
    p.on('console', lambda msg: print(msg.text[:150]) if msg.type == 'error' and 'Failed to load' not in msg.text else None)
    p.clock.set_fixed_time(datetime.fromisoformat('2026-12-14T14:42:00+09:00'))
    p.goto(main)
    p.wait_for_selector('.b-entrance')
    check_width(p, 'home')
    p.locator('.b-link').click()
    p.wait_for_selector('#gate')
    check_width(p, 'gate')
    assert p.locator('.quote').count() == 0
    assert 'TEST 0' not in p.content()
    p.locator('#keyFile').set_input_files(r / 'wrong.key')
    p.wait_for_function("document.getElementById('notice').textContent.includes('키를 확인')")
    assert p.locator('#board').is_hidden()
    p.locator('#keyFile').set_input_files(r / 'demo.key')
    p.wait_for_selector('#board')
    print('unlocked', p.locator('.quote').count(), p.locator('#pill').inner_text())
    assert p.locator('.quote').count() == 10 and p.locator('#pill').inner_text() == '시가 지남'
    assert p.evaluate("localStorage.getItem('engi.b.home.v1')") == 'yes'
    for width in [320, 360, 390, 850, 1440]:
        p.set_viewport_size({'width': width, 'height': 900})
        check_width(p, 'active' + str(width))
    p.set_viewport_size({'width': 390, 'height': 870})
    mode = 'fallback'
    p.goto(main, wait_until='commit')
    p.wait_for_selector('#board')
    mode = 'ok'
    assert p.url.endswith('b.html')
    p.locator('#day').select_option('20261207')
    assert p.locator('#ratio').inner_text() == '346 / 523종목'
    t = sample[1]['stocks']
    assert [v.split(' · ')[-1] for v in p.locator('.stock small').all_text_contents()] == [v['code'] for v in t]
    p.locator('[data-market=KOSPI]').click()
    assert p.locator('.quote').count() == 4
    p.locator('.line').first.click()
    q = p.locator('.calc input').first
    q.fill('10000')
    assert p.locator('.calc b').nth(1).inner_text() == '11,500원'
    q.fill('999999')
    assert p.locator('.gapWarn').count() == 1
    q.fill('')
    assert p.locator('.calc b').first.inner_text() == '—'
    p.locator('[data-market=ALL]').click()
    p.locator('#day').select_option('20261211')
    p.clock.set_fixed_time(datetime.fromisoformat('2026-12-14T08:00:00+09:00'))
    p.reload()
    p.wait_for_selector('#board')
    assert '매수' in p.locator('#pill').inner_text()
    sample[-1].update(above=250, allow=False)
    body = demo()
    p.locator('#refreshBtn').click()
    p.wait_for_function("document.getElementById('pill').textContent==='매수 보류'")
    p.locator('.line').first.click()
    check_width(p, 'calc')
    p.clock.set_fixed_time(datetime.fromisoformat('2026-12-14T18:30:00+09:00'))
    p.reload()
    p.wait_for_selector('#board')
    assert p.locator('#pill').inner_text() == '새 자료 대기'
    mode = 'fail'
    p.locator('#refreshBtn').click()
    p.wait_for_function("document.getElementById('notice').textContent.includes('최신 결과를 확인하지')")
    assert p.locator('#pill').inner_text() == '갱신 확인 필요'
    mode = 'ok'
    p.locator('#refreshBtn').click()
    p.wait_for_function("document.getElementById('notice').textContent===''")
    p.on('dialog', lambda dialog: dialog.accept())
    with p.expect_navigation():
        p.locator('#forget').click()
    p.wait_for_selector('#gate')
    p.reload()
    p.wait_for_selector('#gate')
    assert p.locator('#board').is_hidden()
    assert p.evaluate("localStorage.getItem('engi.b.home.v1')") is None
    p.locator('#saveKey').uncheck()
    p.locator('#keyFile').set_input_files(r / 'demo.key')
    p.wait_for_selector('#board')
    p.reload()
    p.wait_for_selector('#gate')
    assert p.locator('#board').is_hidden()
    for tab in ['kr', 'theme', 'us', 'search']:
        p.goto(main + '?tab=' + tab)
        p.wait_for_selector('#panel-' + tab + '.active')
        assert p.locator('button.tab.active').count() == 1
    assert all((x[-1] == 'GET' for x in requests))
    assert not any(('99000' in path for _, path, _ in requests))
    assert not errors, errors
    print('PASS mobile, desktop, key imports, wrong key, 6 dates, synthetic ranks, filters, calculator, premarket, stale, unavailable, auto-open, revoke, temporary mode, legacy tabs')
    context.close()
if __name__ == '__main__':
    with sync_playwright() as pl:
        b = pl.chromium.launch(executable_path=shutil.which('google-chrome') or shutil.which('chromium'), args=['--no-sandbox', '--disable-dev-shm-usage'])
        maincheck(b)
        b.close()
