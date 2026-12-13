import collect as c, tempfile, json, sqlite3
from unittest.mock import patch
from pathlib import Path
def sample(d):
    return [dict(BAS_DD=d,ISU_CD=f'{i:06d}',ISU_NM='샘플',TDD_OPNPRC='1,010',TDD_HGPRC='1020',TDD_LWPRC='990',TDD_CLSPRC='1000',ACC_TRDVOL='0' if i==0 else '150',ACC_TRDVAL='150000') for i in range(330)]
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); db=c.init(root);d='20250102'
    assert c.decode(json.dumps({'OutBlock_1':sample(d)}).encode())==sample(d)
    try:c.decode(b'{"respCode":"401"}');assert False
    except c.Auth:pass
    for data in (sample(d)[:10],sample(d)+sample(d),sample('20240102')):
        try:c.save(db,d,'KOSPI',data,d);assert False
        except ValueError:pass
    c.save(db,d,'KOSPI',sample(d),d)
    assert list(c.plans(db,d,d,d))==[(d,'KOSDAQ')]
    c.save(db,d,'KOSDAQ',[],d)
    assert list(c.plans(db,d,d,d))==[(d,'KOSDAQ')]
    assert list(c.plans(db,d,d,'20250103'))==[(d,'KOSDAQ')]
    c.save(db,d,'KOSDAQ',sample(d),d)
    c.save(db,d,'KOSDAQ',sample(d),d)
    assert db.execute('select count(*) from daily_price').fetchone()[0]==660
    assert db.execute("select open,flag from prices where ticker='000000'").fetchone()==(1010,'NO_VOLUME')
    def mock(db,key,date,market):return [] if date=='20250101' else sample(date)
    with patch.object(c,'fetch',side_effect=mock),patch.dict(c.os.environ,{'KRX_TOKEN':'demo'}):
        c.run(db,'20250101','20250103')
        assert not list(c.plans(db,'20250101','20250103','20250106'))
    c.report(db,root,'20250101','20250103','test')
    assert '1,320행' in (root/'report.html').read_text(encoding='utf8')
    assert db.execute('pragma integrity_check').fetchone()==('ok',)
    db.close()
print('PASS')
import check_krx
import io
import contextlib
log = io.StringIO()
with contextlib.redirect_stdout(log):
    with patch.object(c,'fetch',side_effect=mock):
        assert check_krx.check('') == 2
        assert check_krx.check('demo') == 0
    with patch.object(c,'fetch',side_effect=[c.Auth('demo'), []]):
        assert check_krx.check('demo') == 1
    with patch.object(c,'fetch',return_value=sample('20200101')):
        assert check_krx.check('demo') == 1
assert 'demo' not in log.getvalue() and '샘플' not in log.getvalue()
print('Smoke-test mocks PASS')
