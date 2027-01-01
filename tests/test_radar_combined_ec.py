from collections import Counter
from copy import deepcopy
from streamlit.testing.v1 import AppTest
import pytest
from modules import radar_combined as mix, candidate_radar as radar
from test_radar_opportunities_dr import frame, NOW, store, scan


def candidate(t,k,s,delta=0,turn=0):
    parts=[65,turn,20,50,45,50,40,50,50]
    return dict(ticker=t,light_score=55,signal_day='2026-11-06',signal_checked=True,
                trading=dict(ticker=t,day='2026-11-06',Kurzfrist=k,Swing=s,
                    delta={'Swing':delta},parts={'Kurzfrist':parts},rr={'Swing':0.1,'Kurzfrist':0.01}))


def test_quotas_no_crv_gate_specialists_and_overlap():
    data=[candidate('BOTH',100,100,99,100)]
    data.extend(candidate('K'+str(i),95-i,30) for i in range(10))
    data.extend(candidate('S'+str(i),40,95-i) for i in range(10))
    data.extend([candidate('A',22,21,30),candidate('B',32,31,20),candidate('C',23,30,15),
                 candidate('D',34,30,-5,89),candidate('E',37,31,-1,88)])
    before=deepcopy(data)
    result=mix.shortlist(data+[data[0]],200)
    assert data==before and len(result)==len(data)
    chosen=result[:15]
    assert Counter(r['selection_reason'] for r in chosen)=={'Kurzfrist':6,'Swing':6,'Verbesserung':2,'Frühe Trendwende':1}
    assert [r['ticker'] for r in chosen[-3:]]==['A','B','D']
    assert {r['ticker'] for r in chosen[:12]}=={'BOTH',*('S'+str(i) for i in range(6)),*('K'+str(i) for i in range(5))}
    assert all(not x['selection_reason'] for x in result[15:])
    assert mix.shortlist(data[::-1])==result


def test_missing_history_selection_no_stale_when_scores_available():
    rows=[candidate(str(i),100-i,90-i) for i in range(20)]
    rows[-1]['signal_checked']=False
    ranked=mix.shortlist(rows)
    assert [r['ticker'] for r in ranked[:15]]==[str(i) for i in range(15)]
    assert [r['selection_reason'] for r in ranked[12:15]]==[mix.FILL]*3
    assert len([r for r in mix.shortlist([rows[0],rows[-1]]) if r['selection_reason']])==1
    assert mix.shortlist([rows[-1]])[0]['selection_reason']==mix.LEGACY
    assert [x['selection_reason'] for x in mix.shortlist(rows,4)[:4]]==[mix.SHORT,mix.SWING]*2


@pytest.mark.parametrize('limit,expected',[(80,15),(4,4)])
def test_default_and_exact_calls(store,limit,expected):
    loaded=[];full=[]
    entries=['T'+chr(65+i) for i in range(22)]
    def load(t):
        loaded.append(t)
        return frame(t)
    def analyze(ticker,**kw):
        full.append(ticker)
        return dict(ticker=ticker,df=frame(ticker),price=100.,confidence_info={'coverage':1.})
    p=radar.run_two_stage_scan(universe='Eigene Liste',style='Leader',entries=entries,history_loader=load,
        storage=store,clock=lambda:NOW,full_analysis_limit=limit,analyze=analyze,
        decide=lambda *_:dict(grade='A',score=80,bucket='Jetzt prüfbar'),
        entry_package=lambda *_:dict(price=100.,stop=97.,tp1=101.,crv=.33,entry_zone='99–100',entry_distance_pct=0.))
    assert radar.snapshot_valid(p) and p['signals_saved']
    assert loaded==entries and full==p['preselected_symbols'] and len(set(full))==len(full)==expected
    assert p['light_profile']==mix.COMBINED
    assert p['key']==radar.request_key('Eigene Liste','Leader',entries)
    assert p['key']!=radar.request_key('Eigene Liste','Leader',entries,profile='Klassisch')
    assert radar.save_snapshot(store,p)[0]
    assert radar.load_snapshot(store,p['key'])['preselection']==p['preselection']


def test_streamlit_default_and_classic(store):
    app=AppTest.from_string("""
import streamlit as st
from modules.candidate_radar_ui import render_candidate_radar
from test_radar_combined_ec import *
st.session_state.setdefault('radar_universe','Eigene Liste')
st.session_state.setdefault('radar_custom_input','FAST,HALO')
def fake_scan(**kw):
    st.session_state.calls.append(kw['profile'])
    return st.session_state.scans[kw['profile']]
def fail(*a,**k): raise AssertionError('no external calls')
render_candidate_radar(st,storage=st.session_state.store,scan=fake_scan,clock=lambda:NOW,
    catalog_loader=lambda:[],watchlists_loader=lambda:[],positions_loader=lambda:{},
    pattern_provider_factory=fail,queue_watchlist=fail)
""")
    app.session_state.store=store
    app.session_state.calls=[]
    app.session_state.scans={k:scan(store,k) for k in (mix.COMBINED,'Klassisch')}
    app.run(timeout=25)
    assert not app.exception and app.selectbox(key='radar_dr_profile').value==mix.COMBINED
    app.button(key='radar_v3021_run').click().run()
    assert not app.exception and app.session_state.calls==[mix.COMBINED]
    assert 'Vorauswahl' in app.dataframe[0].value
    app.selectbox(key='radar_dr_profile').select('Klassisch').run()
    assert len(app.session_state.calls)==1
    app.button(key='radar_v3021_run').click().run()
    assert not app.exception and app.session_state.calls==[mix.COMBINED,'Klassisch']
