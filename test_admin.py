from streamlit.testing.v1 import AppTest
from pathlib import Path
import gzip

def button(a,label):
    return next(b for b in a.button if b.label==label).click().run()

def test_admin():
    a=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=45)
    a.run()
    assert not any('Admin' in b.label for b in a.button)
    a.secrets['ADMIN_CODE']='temporary-test'
    a.run()
    button(a,'⚙ Admin')
    next(t for t in a.text_input if t.label=='Code administrateur').set_value('temporary-test')
    button(a,'Activer le contrôle')
    assert not a.exception
    next(r for r in a.radio if r.label=='Source').set_value('Démonstration').run()
    button(a,'Charger la démonstration')
    j=a.session_state['_journal']
    assert len(j['events'])>=4
    first=j['events'][0]['apres']['sha256']
    frozen=gzip.decompress(j['files'][first])
    button(a,'Voir les transformations')
    assert not a.exception
    a.sidebar.radio[0].set_value('Entraînement').run()
    next(c for c in a.checkbox if 'construction' in c.label).check()
    button(a,'Entraîner le modèle')
    assert not a.exception and not a.error
    assert a.session_state.project['models']
    assert frozen==gzip.decompress(j['files'][first])
    assert any('Entrée XGBoost' in e['action'] for e in j['events'])
    button(a,'Verrouiller et effacer')
    assert '_journal' not in a.session_state

def test_trace_immutable():
    import audit,pandas as pd,time,io,zipfile
    j=dict(files={},events=[],size=0,ctx={},full=False,until=time.time()+3600)
    token=audit._current.set(j)
    try:
        d=pd.DataFrame({'y':[10]})
        audit.trace('Source A',d,d)
        d.loc[0,'y']=50
        audit.trace('Source B',d,d)
        with zipfile.ZipFile(io.BytesIO(audit.export(j))) as z:
            assert [pd.read_csv(io.BytesIO(z.read(e['apres']['sha256']+'.csv'))).y.iloc[0] for e in j['events']]==[10,50]
    finally: audit._current.reset(token)
