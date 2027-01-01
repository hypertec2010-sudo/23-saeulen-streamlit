from streamlit.testing.v1 import AppTest
from modules import candidate_radar as radar, radar_combined as mix, radar_patterns as patterns
from test_radar_opportunities_dr import store, NOW, scan
from test_chart_patterns_cm import fixture


def data(t):
    f=fixture('double_top' if t=='FAST' else 'bull_flag','confirmed')['df']
    f.attrs['chsm_history']=dict(fetched_at='2026-11-06T22:00Z')
    return f


def test_integrated_patterns(store):
    p=scan(store,mix.COMBINED,loader=data)
    assert p['style']=='Ausgewogen' and len(p['preselected_symbols'])==1
    for row in p['preselection']:
        assert row['light_score']==radar.build_light_candidate(data(row['ticker']),ticker=row['ticker'],style='Ausgewogen')['light_score']
    assert radar.save_snapshot(store,p)[0]
    saved=radar.load_snapshot(store,p['key'])
    hits=patterns.pattern_hits(patterns.light_patterns(saved))
    assert {h['ticker'] for h in hits}=={'FAST','HALO'}
    assert all(len(h['evidence']['patterns'])==6 and h['evidence']['chart'] for h in hits)
    assert scan(store,'Klassisch')['style']=='Leader'


def test_ui(store):
    app=AppTest.from_string("""
import streamlit as st
from modules.candidate_radar_ui import render_candidate_radar
from test_radar_integrated_ed import *
st.session_state.setdefault('radar_universe','Eigene Liste')
st.session_state.setdefault('radar_custom_input','FAST,HALO')
st.session_state.setdefault('radar_screening_style','Leader')
def run(**kw):
    st.session_state.calls.append(kw['style'])
    return scan(st.session_state.db,kw['profile'],loader=data)
def fail(*a,**kw):raise AssertionError('no provider')
render_candidate_radar(st,storage=st.session_state.db,scan=run,clock=lambda:NOW,
    catalog_loader=lambda:[],watchlists_loader=lambda:[],positions_loader=lambda:{},
    pattern_provider_factory=fail,queue_watchlist=fail)
""",default_timeout=30)
    app.session_state.db=store
    app.session_state.calls=[]
    app.run()
    assert app.selectbox(key='radar_v3021_style').value=='Ausgewogen'
    app.button(key='radar_v3021_run').click().run()
    assert not app.exception and 'Chartmuster' in app.dataframe[0].value
    app.radio(key='eb_section').set_value('Chartmuster').run()
    assert not app.exception and set(app.dataframe[0].value.Ticker)=={'FAST','HALO'}
    app.selectbox(key='radar_patterns_relevance').select('Swing').run()
    app.selectbox(key='radar_v3021_style').select('Turnaround').run()
    assert app.selectbox(key='radar_dr_profile').value=='Klassisch'
    app.selectbox(key='radar_dr_profile').select(mix.COMBINED).run()
    assert app.selectbox(key='radar_v3021_style').value=='Ausgewogen'
    assert not app.exception and app.session_state.calls==['Ausgewogen']
