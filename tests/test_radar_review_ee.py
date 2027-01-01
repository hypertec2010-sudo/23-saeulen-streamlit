from copy import deepcopy
import pytest
from modules.radar_review import compare, overview
from test_radar_dashboard_eb import example, NOW, store
from test_radar_integrated_ed import data, scan, mix
from streamlit.testing.v1 import AppTest


def history():
    return {(d,t):dict(ticker=str(t), day=f'2026-11-{d:02}',Kurzfrist=59 if t<5 else 60,
        Swing=74 if t<5 else 75, coverage={'Kurzfrist':95,'Swing':100},
        results={'5':2 if t<5 else 1,'10':-1 if t<5 else 2},low={'5':-1,'10':-2})
        for d in range(1,11) for t in range(10)}


def test_compare():
    h=history()
    before=deepcopy(h)
    r=compare(h,'Kurzfrist',60,5,10)
    assert r['verdict']=='Möglicherweise zu streng' and r['days']==10 and r['above']==50
    assert r['stats'][0]['net']==pytest.approx(1.9)
    assert compare(h,'Swing',75,10,10)['verdict']=='Obere Gruppe stärker'
    assert h==before


def test_open_stale_mismatched_and_errors():
    h=history()
    for e in h.values():
        if e['Kurzfrist']==59:e['coverage']['Kurzfrist']=100
    h[1,2]['error']='gap'
    h[2,3]['results']={}
    r=compare(h,'Kurzfrist',60,5,10)
    assert r['complete']==98 and r['errors']==1 and r['days']==0
    assert r['verdict'].startswith('Zu wenig')
    assert compare({},'Swing',75,10,10)['stats'][0]['net'] is None


def test_whole_list(store):
    p,f=example(store,2)
    a,_=overview(p,[f],NOW,True)
    assert a['Kurzfrist']['count']==2 and f['ticker'] in a['Kurzfrist']['worthy']
    assert f['ticker'] not in a['Swing']['worthy']
    f['gates']=['blocked']
    a,_=overview(p,[f],NOW,True)
    assert a['Kurzfrist']['blocked']>=1 and not a['Kurzfrist']['worthy']
    assert overview(p,[f],NOW,False)[0]['Swing']['count']==0


def test_patterns(store):
    p=scan(store,mix.COMBINED,loader=data)
    assert len(overview(p,p['rows'],NOW,True)[1]['checked'])==2


def test_read_ed_snapshot_without_scan(store):
    from modules import candidate_radar as radar
    p=scan(store,mix.COMBINED,loader=data,model_version='v30.21ed')
    assert radar.save_snapshot(store,p)[0]
    app=AppTest.from_string("""
import streamlit as st
from modules.candidate_radar_ui import render_candidate_radar
from test_radar_review_ee import NOW
st.session_state.setdefault('radar_universe','Eigene Liste')
st.session_state.setdefault('radar_custom_input','FAST,HALO')
def fail(*a,**kw):raise AssertionError('no provider')
render_candidate_radar(st,storage=st.session_state.db,scan=fail,clock=lambda:NOW,
    catalog_loader=lambda:[],watchlists_loader=lambda:[],positions_loader=lambda:{},
    pattern_provider_factory=fail,queue_watchlist=fail,model_version='v30.21ee')
""",default_timeout=30)
    app.session_state.db=store
    app.run()
    assert not app.exception and any('Gesamtüberblick über 2' in m.value for m in app.markdown)
    app.radio(key='eb_section').set_value('Erfolgskontrolle').run()
    assert not app.exception and app.radio(key='eb_stage').value=='Radar-Light'
    app.radio(key='eb_stage').set_value('Vollanalyse').run()
    assert not app.exception and len(app.dataframe[0].value)==8
