from copy import deepcopy
import pytest
from streamlit.testing.v1 import AppTest
from modules import radar_dashboard as dash, candidate_radar as radar, trading_scores as ts
from test_radar_opportunities_dr import store, scan, book, NOW


def example(store,rr):
    p=scan(store)
    f=p['rows'][0]
    f.update(valid_setup=True,status=radar.READY,gates=[],entry_distance_pct=0,chart_audit={},
             rr_package=dict(crv_now=rr,crv_now_eligible=True,crv_entry=2,crv_entry_eligible=True))
    s=f['trading']
    s.update(Kurzfrist=82,Swing=65)
    s['coverage']['Kurzfrist']=100
    s['rr']['Kurzfrist']=2
    s['parts']['Kurzfrist'][6]=80
    return p,f


@pytest.mark.parametrize('rr,expected',[(None,'🟡'),(0,'🟠'),(.7,'🟠'),(1,'🟡'),(1.4999,'🟡'),(1.5,'🟢'),(3,'🟢')])
def test_no_exclusion_or_rounding(store,rr,expected):
    p,f=example(store,rr)
    orig=deepcopy(p)
    ranked=dash.rank(p,[f],NOW,True,dash.LISTS[1])
    assert len(ranked)==2 and ranked[0]['ticker']==f['ticker']
    assert ranked[0]['lamp'].startswith(expected)
    assert p==orig
    if rr==1.4999:assert dash.fmt(rr)=='<1,50'


def test_distinct_technical_basis_and_hard_veto(store):
    p,f=example(store,.7)
    f['entry_distance_pct']=-1
    def focus():
        return next(x for x in dash.rank(p,[f],NOW,True) if x['full'])
    assert focus()['basis']=='Entry' and focus()['rr']==2
    f['rr_package']['crv_entry_eligible']=False
    assert focus()['rr'] is None and focus()['lamp'].startswith('🟡')
    f['entry_distance_pct']=1
    assert focus()['over']
    f['gates']=['Earnings']
    assert focus()['lamp'].startswith('🔴')
    assert all(not x['score'] for x in dash.rank(p,[f],NOW,False))
    assert not dash.rank(p,[f],NOW,False,dash.LISTS[1])


def test_lists_and_failed_full(store):
    p,f=example(store,2)
    s=f['trading']
    s['parts']['Kurzfrist'][6]=20
    s['parts']['Kurzfrist'][1]=80
    s['parts']['Kurzfrist'][0]=60
    assert not dash.rank(p,[f],NOW,True,dash.LISTS[3])
    s['delta']={'Swing':8,'Kurzfrist':-9}
    assert dash.rank(p,[f],NOW,True,dash.LISTS[3])[0]['name']=='Swing'
    assert dash.rank(p,[f],NOW,True,dash.LISTS[4])[0]['lamp'].startswith('🔵')
    p['errors']=[{'ticker':'FAST'}]
    assert dash.rank(p,[f],NOW,True)[-1]['lamp'].startswith('⚫')


def test_performance_separates_sources(store):
    p=scan(store)
    observations=book(store,p)[ts.FULL]
    e=next(iter(observations.values()))
    assert 'model_rr' in e and 'technical_rr' in e
    e['technical_rr']={'Jetzt':.8,'Entry':1.6}
    e['results']={'5':1.5}
    assert dash.crv_report(observations,5,10,'Jetzt')[0]['CRV']=='Unter 1R'
    assert dash.crv_report(observations,5,10,'Entry')[0]['Median netto %']==pytest.approx(1.4)
    assert not dash.crv_report({'old':{}},5,10)


def test_real_ui_reads_only(store):
    p=scan(store,model_version='v30.21ea')
    p['owner']='test'
    script="""
import streamlit as st
from modules.candidate_radar_ui import render_candidate_radar
from test_radar_dashboard_eb import *
from unittest.mock import patch
st.session_state.setdefault('radar_universe','Eigene Liste')
st.session_state.setdefault('radar_screening_style','Leader')
st.session_state.setdefault('radar_custom_input','FAST,HALO')
st.session_state.setdefault('radar_dr_profile','Kurzfrist')
class Storage:
    user_id='test'
    def load_namespace(self,*a,**k):return st.session_state.payload
    def status(self):return {}
def forbidden(*a,**k):raise AssertionError('no provider, analysis or queue')
with patch.object(dash.radar_scores.op,'read',return_value=('key',st.session_state.book)):
    render_candidate_radar(st,storage=Storage(),scan=forbidden,positions_loader=lambda:{},
      watchlists_loader=lambda:[],catalog_loader=lambda:[],queue_watchlist=forbidden,
      clock=lambda:NOW,model_version='v30.21eb',pattern_provider_factory=forbidden)
"""
    app=AppTest.from_string(script)
    app.session_state.payload=p
    app.session_state.book=book(store,p)
    app.run(timeout=20)
    assert not app.exception
    assert set(app.dataframe[0].value.Aktie)=={'FAST','HALO'}
    for choice in dash.LISTS[1:]:
        app.radio(key='eb_mode').set_value(choice).run()
        assert not app.exception
    for choice in dash.SECTIONS[1:]:
        app.radio(key='eb_section').set_value(choice).run()
        assert not app.exception


@pytest.mark.parametrize('phase',['invalid','missed','unsuitable','blocked'])
def test_damaged_structure_cannot_be_green(store,phase):
    p,f=example(store,3)
    f['chart_audit']={'phase':phase}
    item=next(r for r in dash.rank(p,[f],NOW,True) if r['full'])
    assert item['lamp'].startswith(('🔴','🟠'))
