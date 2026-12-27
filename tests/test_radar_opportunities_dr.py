from types import SimpleNamespace
import json
import pandas as pd
import pytest
from modules import candidate_radar as radar, radar_opportunities as dr, provider_manager
from modules.storage.manager import StorageManager
from modules.storage.local_backend import LocalJsonBackend

NOW = pd.Timestamp('2026-11-06T23:00Z').to_pydatetime()


def frame(ticker):
    index = pd.bdate_range(end='2026-11-06', periods=90)
    c = pd.Series(range(30,120), index=index, dtype=float) if ticker=='FAST' else pd.Series(100.,index=index)
    f = pd.DataFrame(dict(Open=c, High=c+1, Low=c-1, Close=c, Volume=100.))
    if ticker=='HALO':
        f.iloc[-1]=[99,101,98,100.8,200]
    f.attrs['chsm_history']=dict(fetched_at='2026-11-06T22:00Z')
    return f


@pytest.fixture
def store(monkeypatch,tmp_path):
    monkeypatch.setattr(provider_manager,'get_market_data_provider',lambda:SimpleNamespace(quarantine_state=lambda:None))
    return StorageManager(user_id='test',local_backend=LocalJsonBackend(tmp_path))


def scan(store, profile='Kurzfrist', loader=frame, now=NOW, **kwargs):
    requests, analyzed = [], []
    def load(t):
        requests.append(t)
        return loader(t)
    def analyze(ticker,**kw):
        analyzed.append(ticker)
        return dict(ticker=ticker,df=frame(ticker),price=100.,confidence_info={'coverage':1.})
    p=radar.run_two_stage_scan(universe='Eigene Liste',style='Leader',entries=['FAST','HALO'],
        history_loader=load, storage=store, profile=profile, clock=lambda:now,
        full_analysis_limit=1, analyze=analyze, decide=lambda *_:dict(grade='A',score=80,bucket='Jetzt prüfbar'),
        entry_package=lambda *_:dict(price=100.,stop=97.,tp1=110.,crv=3.,entry_zone='99–100',entry_distance_pct=0.), **kwargs)
    assert requests==['FAST','HALO']
    assert analyzed==p['preselected_symbols']
    return p


def book(store,p):
    return dr.op.read(store,dr.scope('Eigene Liste','Leader',p['symbols_hash']),True)[1]


def test_promotes_before_full_without_more_calls_and_tracks_nonfinalists(store):
    classic=scan(store,'Klassisch')
    assert classic['preselected_symbols']==['FAST']
    assert classic['signals_saved'] and len(book(store,classic)['events'])==1
    assert dr.tables(classic,NOW,True)[0][0]['Vollanalyse']=='Nur Vorscan'
    short=scan(store)
    swing=scan(store,'Swing')
    assert short['preselected_symbols']==swing['preselected_symbols']==['HALO']
    assert len({p['key'] for p in (classic,short,swing)})==3
    assert len(book(store,short)['events'])==1
    assert short['preselection'][0]['light_score']<short['preselection'][1]['light_score']
    assert radar.snapshot_valid(short) and radar.save_snapshot(store,short)[0]
    saved=radar.load_snapshot(store,short['key'])
    assert '__chart_patterns' not in json.dumps(saved)
    hits,_=dr.tables(saved,NOW,True)
    assert hits[0]['Kurzfrist']=='🟢' and hits[0]['Setup']=='Bärenfalle'
    assert dr.tables(saved,NOW,False)[0][0]['Kurzfrist']=='–'
    later=pd.Timestamp('2026-11-09T23:00Z')
    assert dr.tables(saved,later,True)[0][0]['Kurzfrist']=='–'
    def advance(t):
        f=frame(t)
        f.loc[pd.Timestamp('2026-11-09')]=[101.,103.,100.,102.,100.]
        f.attrs['chsm_history']['fetched_at']='2026-11-09T22:00Z'
        return f
    p=scan(store,loader=advance,now=later)
    e=next(iter(book(store,p)['events'].values()))
    assert e['results']['1']['status']=='Bestätigt'


def test_stale_excluded_without_blocking_legacy(store):
    def stale(t):
        f=frame(t)
        f.attrs.clear()
        return f
    p=scan(store,loader=stale)
    assert p['preselected_symbols']==['FAST']
    assert not dr.tables(p,NOW,True)[0] and not book(store,p)['events']


def test_cached_reference_only(store):
    ref=frame('SPY')
    ref['Close']=[100.,98.]*45
    def signals():
        p=scan(store,cached_index=lambda t:('SPY',ref))
        return {r['Setup'] for r in dr.tables(p,NOW,True)[0]}
    assert 'Relative Stärke' in signals()
    ref.attrs['chsm_history']['fetched_at']='2026-11-06T19:00Z'
    assert 'Relative Stärke' not in signals()


def test_rank_profile():
    a=dict(ticker='A',light_score=90,signals=[dict(short=0,swing=2,dist=3)])
    b=dict(ticker='B',light_score=60,signals=[dict(short=2,swing=1,dist=.5)])
    assert dr.priority(a,'Swing')<dr.priority(b,'Swing')
    assert dr.priority(a,'Kurzfrist')>dr.priority(b,'Kurzfrist')


def test_abort(store):
    def fail(t):
        if t=='HALO':raise RuntimeError('HTTP 429 Too Many Requests')
        return frame(t)
    p=scan(store,loader=fail)
    assert not p['completed'] and not book(store,p)['scores']


def test_score_from_prior_day_only(store):
    p=scan(store)
    identity=dr.scope('Eigene Liste','Leader',p['symbols_hash'])
    key,b=dr.op.read(store,identity)
    b['scores']['HALO']['2026-11-05']=10
    assert store.save_namespace(key,b)
    p=scan(store)
    hits,_=dr.tables(p,NOW,True)
    h=next(h for h in hits if h['Setup']=='Signalbeschleunigung')
    assert h['Grund'].startswith('Radar-Light-Score 10')


def test_ui_no_rescan(store):
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from test_radar_opportunities_dr import dr,NOW
from unittest.mock import patch
with patch.object(dr.op,'read',return_value=('key',st.session_state.book)):
    dr.render(st,None,st.session_state.payload,NOW,True)
""")
    p=scan(store)
    app.session_state['payload']=p
    app.session_state['book']=book(store,p)
    app.run(timeout=20)
    assert not app.exception and app.dataframe[0].value.Setup.tolist()==['Bärenfalle']
    app.radio[0].set_value('Swing').run()
    app.checkbox[0].check().run()
    assert not app.exception and len(app.dataframe)==3
