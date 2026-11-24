"""Request-local diagnostics. No raw errors, URLs, prices, tokens or accounts."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime,timezone
from functools import wraps
import re

_TRACE=ContextVar('chsm_provider_trace',default=None)
_PHASE=ContextVar('chsm_provider_phase',default=('unknown',''))
KEY='provider_trace_ct'


def safe_symbol(value):
    text=str(value or '').upper()
    return text if re.fullmatch(r'[A-Z0-9.^=\-]{1,24}',text) else 'unknown'


@contextmanager
def capture(ticker):
    record=dict(ticker=safe_symbol(ticker),started_at=datetime.now(timezone.utc).isoformat(),events=[])
    token=_TRACE.set(record)
    try:yield record
    finally:
        record['completed_at']=datetime.now(timezone.utc).isoformat()
        record['operations']=sum(e['kind']=='request' for e in record['events'])
        record['cache_hits']=sum(e['kind']=='cache' for e in record['events'])
        _TRACE.reset(token)


@contextmanager
def phase(symbol,operation):
    token=_PHASE.set((str(operation)[:50],safe_symbol(symbol)))
    try:yield
    finally:_PHASE.reset(token)


def traced(operation):
    def decorate(fn):
        @wraps(fn)
        def wrapped(self,symbol,*args,**kwargs):
            with phase(symbol,operation):return fn(self,symbol,*args,**kwargs)
        return wrapped
    return decorate


def note(kind,symbol=None,operation=None):
    record=_TRACE.get()
    if record is None:return
    current,stock=_PHASE.get()
    if len(record['events'])>=200:record['truncated']=True;return
    record['events'].append(dict(at=datetime.now(timezone.utc).isoformat(),kind=kind,
        symbol=safe_symbol((stock or record['ticker']) if symbol is None else symbol),operation=str(operation or current)[:50]))


def append_session(st,record):
    try:
        prior=list(st.session_state.get(KEY,[]))
        st.session_state[KEY]=(prior+[record])[-500:]
    except Exception:pass


def blocked_rows(tickers):
    return [dict(Ticker=t,Fehler='Nach Provider-Sperre bewusst nicht angefragt.',Status='Nicht angefragt (Provider-Sperre)',
        **{'Temporär':False,'Rate-Limit':True}) for t in tickers]


def has_limit(errors):
    try:return bool(not errors.empty and 'Rate-Limit' in errors and errors['Rate-Limit'].fillna(False).any())
    except (AttributeError,TypeError,ValueError):return False


def render(st):
    records=st.session_state.get(KEY,[])
    if not records:return
    import json
    rows=[dict(Ticker=r['ticker'],Provideroperationen=r.get('operations',0),Cachetreffer=r.get('cache_hits',0),
        Status=r.get('status','unknown'),Beginn=r['started_at'],Ende=r.get('completed_at')) for r in records]
    with st.expander('Yahoo-Abfrageprotokoll · letzter Watchlist-Lauf',expanded=False):
        st.caption('Gezählt werden zentrale Provider-Operationen, nicht einzelne HTTP-Aufrufe innerhalb von yfinance. Gespeichert nur in dieser Sitzung; maximal 500 Tickerprüfungen mit je 200 Ereignissen. Keine API-Schlüssel, Cookies, Depotwerte, Preise oder Rohfehlermeldungen.')
        st.dataframe(rows,hide_index=True,use_container_width=True)
        limits=[(r,e) for r in records for e in r['events'] if e['kind']=='rate_limited']
        if limits:
            r,e=limits[0];st.warning('Erste erkannte Begrenzung: '+r['ticker']+' · '+e['operation']+' · '+e['at'])
        st.download_button('Abfrageprotokoll herunterladen',json.dumps(dict(version=1,records=records),ensure_ascii=False,indent=2),
            file_name='CHSM_Yahoo_Abfrageprotokoll.json',mime='application/json',key='provider_trace_download_ct')
