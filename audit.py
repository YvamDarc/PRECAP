"""Journal éphémère : aucune donnée de contrôle dans le projet ou dans un cache partagé."""
from contextvars import ContextVar
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import gzip
import json
import hmac
import time
import streamlit as st

_current=ContextVar('trace',default=None)
LIMIT=64*1024**2

def enabled():
    return _current.get() is not None

def trace(label,before,after,**context):
    j=_current.get()
    if j is None: return
    if time.time()>j['until']: return
    refs=[]
    for df in (before,after):
        raw=df.to_csv(index=False,sep=';',lineterminator='\n',na_rep='<NA>').encode('utf-8-sig')
        digest=sha256(raw).hexdigest()
        if digest not in j['files']:
            data=gzip.compress(raw,compresslevel=2,mtime=0)
            if j['size']+len(data)>LIMIT:
                j['full']=True; return
            j['files'][digest]=data; j['size']+=len(data)
        refs.append(dict(sha256=digest,lignes=len(df),colonnes=len(df.columns),types={str(k):str(v) for k,v in df.dtypes.items()}))
    entry=dict(action=label,avant=refs[0],apres=refs[1],contexte={**j['ctx'],**context})
    if j['events'] and all(j['events'][-1][k]==v for k,v in entry.items()): return
    if len(j['events'])>=5000:
        j['full']=True;return
    j['events'].append(dict(numero=len(j['events'])+1,heure=datetime.now(timezone.utc).isoformat(),**entry))

def context(**kw):
    if enabled(): _current.get()['ctx']={**_current.get()['ctx'],**kw} if kw else {}

def export(j):
    buf=BytesIO()
    with ZipFile(buf,'w',ZIP_DEFLATED,compresslevel=2) as z:
        z.writestr('journal.json',json.dumps(j['events'],ensure_ascii=False,indent=2,default=str))
        for key,data in j['files'].items(): z.writestr(key+'.csv',gzip.decompress(data))
    return buf.getvalue()

def clear():
    st.session_state.pop('_journal',None)
    st.session_state.pop('_admin_login_open',None)
    _current.set(None)

def login(code):
    with st.form('admin_login',clear_on_submit=True):
        password=st.text_input('Code administrateur',type='password')
        go=st.form_submit_button('Activer le contrôle')
    if go:
        if time.time()<st.session_state.get('_retry',0):
            st.warning('Attendre quelques secondes avant de réessayer.');return
        if not code or not hmac.compare_digest(str(code).encode(),password.encode()):
            st.session_state._retry=time.time()+3
            st.error('Accès refusé.');return
        st.session_state.pop('_admin_login_open',None)
        st.session_state._journal=dict(key=sha256(str(code).encode()).hexdigest(),files={},events=[],size=0,ctx={},full=False,until=time.time()+3600)
        st.rerun()

@st.dialog('Journal des transformations',width='large')
def inspect():
    j=st.session_state.get('_journal')
    if not j or time.time()>j['until']:
        clear();st.rerun()
    if j['full']: st.warning('Limite atteinte : journal incomplet. Exporter puis réactiver le contrôle.')
    if not j['events']: st.info('Effectuer une opération pour voir ses entrées et sorties.');return
    event=st.selectbox('Étape',j['events'][::-1],format_func=lambda e:f"{e['numero']} · {e['heure'][11:19]} UTC · {e['action']} · {e['contexte'].get('modele','')}")
    st.json(event['contexte'],expanded=False)
    for col,side in zip(st.columns(2),['avant','apres']):
        ref=event[side]; raw=gzip.decompress(j['files'][ref['sha256']])
        col.markdown('**'+('Avant' if side=='avant' else 'Après')+f" · {ref['lignes']} lignes × {ref['colonnes']}**")
        col.caption('SHA-256 · '+ref['sha256'][:16])
        col.download_button('CSV '+side,raw,f"{event['numero']}_{side}.csv",'text/csv',on_click='ignore')
        import csv,io,itertools,pandas as pd
        rows=csv.reader(io.StringIO(raw.decode('utf-8-sig')),delimiter=';')
        names=next(rows,[])
        if names: col.dataframe(pd.DataFrame(list(itertools.islice(rows,30)),columns=names),hide_index=True)
    st.json(event,expanded=False)
    st.download_button('Journal complet et CSV compressés',export(j),'audit_precap.zip',on_click='ignore')

def panel(code):
    clear_expired=st.session_state.get('_journal')
    if not code or (clear_expired and (time.time()>clear_expired['until'] or clear_expired.get('key')!=sha256(str(code).encode()).hexdigest())): clear()
    j=st.session_state.get('_journal')
    _current.set(j)
    if not code:return
    if not j:
        if st.sidebar.button('⚙ Admin',type='tertiary'):
            st.session_state['_admin_login_open']=not st.session_state.get('_admin_login_open',False)
        if st.session_state.get('_admin_login_open'):
            with st.sidebar:
                login(code)
        return
    context()
    st.sidebar.caption('Contrôle actif · 1 h · session uniquement')
    if st.sidebar.button('Voir les transformations'): inspect()
    if st.sidebar.button('Verrouiller et effacer',type='tertiary'):clear();st.rerun()

def footer():
    if enabled():
        if _current.get()['full']: st.warning('Journal saturé : exporter puis réactiver le contrôle.')
        if st.button('↔ Contrôler les données',type='tertiary'): inspect()
