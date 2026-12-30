from copy import deepcopy
import json
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from modules import trading_scores as ts, opportunities as op, live_priorities as live, risk_comparison as rc
from modules import radar_scores, single_opportunities as single
from test_radar_opportunities_dr import store,scan,frame,book
from test_opportunities_dq import sample,empty,NOW
from test_single_opportunities_dy import stock

def calc(row):
    bars,_,hits,_=op.inspect_row(row,empty(),NOW)
    return ts.calculate(row,bars,hits)

def test_bands_weights_coverage_and_no_duplicate():
    r=sample()
    original=deepcopy(r)
    s=calc(r)
    assert r==original and s['delta']=={}
    assert ts.W['Kurzfrist']==(20,15,15,10,10,10,5,5,10)
    assert ts.W['Swing']==(10,10,15,15,10,10,15,5,10)
    assert [ts.band(i)[0] for i in [0,30,45,60,75,85,100]]==list('🔴🟠⚪🟡🟢🟣🟣')
    for name in ts.W:
        assert sum(ts.W[name])==100 and s['coverage'][name]==95
        assert s[name]==round(sum((x or 0)*w for x,w in zip(s['parts'][name],ts.W[name]))/95)
    bars,_,hits,_=op.inspect_row(r,empty(),NOW)
    assert ts.calculate(r,bars,hits*3)==s
    r[op.KEY]['volumes']={}
    assert calc(r)['coverage']['Swing']==85
    r[op.KEY]['bench']={b['date']:100 for b in bars}
    assert calc(r)['coverage']['Swing']==90

def test_direction_and_recency():
    r=sample()
    p=r['__chart_patterns']
    p['patterns']=[dict(phase='confirmed',direction=1,confirmed_at=NOW.date().isoformat())]
    assert calc(r)['parts']['Kurzfrist'][3]==100
    p['patterns'][0]['direction']=-1
    assert calc(r)['parts']['Kurzfrist'][3]==0
    p['patterns'][0]['projection_touched']=True
    assert calc(r)['parts']['Kurzfrist'][3]==50
    p['patterns'][0].update(projection_touched=False,confirmed_at='2026-10-12')
    assert calc(r)['parts']['Swing'][3]==50

def test_outcomes_delta_same_day_gap_and_cost():
    b=empty()
    r=sample()
    op.record(b,[r],NOW)
    first=deepcopy(b[ts.KEY])
    op.record(b,[r],NOW)
    assert first==b[ts.KEY]
    later=sample('2026-11-09')
    bars=later['__chart_patterns']['chart']
    bars[-2]=deepcopy(r['__chart_patterns']['chart'][-1])
    bars[-1].update(open=100.,high=105.,low=96.,close=104.)
    time=pd.Timestamp('2026-11-09T23:00Z')
    op.record(b,[later],time)
    score=rc.evaluate(later,b,time)['trading']
    assert score['previous']['day']=='2026-11-06'
    for name in ts.W:
        assert score['delta'][name]==score[name]-calc(r)[name]
    for row in ts.report(b[ts.KEY],1,10):
        if row['Auswertbar']:
            assert row['Median netto %']==pytest.approx(100*(104/100.8-1)-.1)
            assert row['Größter Rückgang %']==pytest.approx(100*(96/100.8-1))
    assert sum(r['Auswertbar'] for r in ts.report(b[ts.KEY],1,10))==2
    assert not any(r['Auswertbar'] for r in ts.report(b[ts.KEY],3,10))
    json.dumps(b,allow_nan=False)
    broken=deepcopy(r)
    broken['__chart_patterns']['chart'][-1]['close']=100.
    assert not rc.evaluate(broken,b,NOW)['trading']['delta']

def test_history_all_windows_and_first_only():
    b=empty()
    op.record(b,[sample()],NOW)
    history=b[ts.KEY]
    bars=sample()['__chart_patterns']['chart']
    for d in pd.bdate_range('2026-11-09','2026-12-15'):
        if op.bounds(d.date(),'US'):
            bars.append(dict(date=d.date().isoformat(),low=95.,close=105.))
    ts.observe(history,live.pending(history),sample(),bars,None,NOW)
    for n in op.DAYS:
        assert all(r['Auswertbar']==1 for r in ts.report(history,n,0))

@pytest.mark.parametrize('which',list(ts.W))
def test_no_extra_loads_and_radar_outcomes(store,which):
    # scan() asserts exact calls on both provider paths.
    p=scan(store,which+'-Score')
    assert p['signals_saved']
    scores=[r['trading'][which] for r in p['preselection']]
    assert sorted(scores,reverse=True)==scores
    assert p['rows'][0]['trading']==p['preselection'][0]['trading']
    assert len(book(store,p)[ts.KEY])==2 and len(book(store,p)[ts.FULL])==1
    assert not radar_scores.current(p['rows'][0],NOW,False)
    assert not radar_scores.current(p['rows'][0],pd.Timestamp('2026-11-09T23:00Z'),True)
    json.dumps(p,allow_nan=False)

def test_radar_score_ui(store):
    payload=scan(store,'Swing-Score')
    app=AppTest.from_string("""
import streamlit as st
from test_trading_scores_ea import *
from unittest.mock import patch
with patch.object(op,'read',return_value=('key',st.session_state.b)):
    radar_scores.render(st,None,st.session_state.p,NOW,True)
""")
    app.session_state.p=payload
    app.session_state.b=book(store,payload)
    app.run(timeout=20)
    assert not app.exception and len(app.dataframe)==2
    assert 'Δ Swing' in app.dataframe[0].value
    app.selectbox(key='ea_trading_ea_days').select(10).run()
    assert not app.exception

def test_equal_single_screener_risk(store):
    r=stock()
    data=single.prepare(r,70,store,now=NOW,capture=True)
    package=single.build_chart_patterns(r,now=NOW)
    row={'Ticker':'HALO','Live-Score':'70/100',op.KEY:op.evidence(r,package),'__chart_patterns':package}
    risk=rc.evaluate(row,empty(),NOW)
    assert risk['trading']==data['trading']==calc(row)
    assert data['book'][ts.KEY]['HALO|2026-11-06']['Swing']==data['trading']['Swing']
    a=dict(live.assess('HALO',70,[]),trading=data['trading'])
    a['trading']['delta']={'Swing':-2}
    b=deepcopy(a)
    b['trading']['delta']['Swing']=1
    b['trading']['Swing']=0
    df=pd.DataFrame({'Ticker':['MISSING','OTHER','HALO']})
    assert live.view(df,{'HALO':a,'OTHER':b},'Swing-Score').Ticker.tolist()==['HALO','OTHER','MISSING']
    assert live.view(df,{'HALO':a,'OTHER':b},'Δ Swing').Ticker.tolist()==['OTHER','HALO','MISSING']

def test_profile_filters_and_focus_basis():
    r=sample()
    assert calc(r)['focus']=='Näherung'
    r['__focus_zones']=dict(basis_date='2026-11-06',available=True,zones=[dict(low=99.,high=100.,count=3)])
    assert calc(r)['focus']=='Fokus-Zonen'
    r['__focus_zones']['stale']=True
    assert calc(r)['focus']=='Näherung'
    ratings={t:dict(live.assess(t,12,[]),trading=dict(calc(r),Swing=x)) for t,x in [('A',65),('B',80),('C',86)]}
    df=pd.DataFrame({'Ticker':['A','B','C','D']})
    assert live.view(df,ratings,swing='Score ab 75').Ticker.tolist()==['B','C']
    assert [i[0] for i in rc.filter_pool([(t,{},v) for t,v in ratings.items()],'Swing-Score')]==['C','B','A']


def test_pattern_radar_existing_frames(store):
    from modules import candidate_radar
    def forbidden(*args,**kwargs):pytest.fail('Unexpected full analysis')
    calls=[]
    def load(t):
        calls.append(t)
        return frame(t)
    p=candidate_radar.run_two_stage_scan(universe='Eigene Liste',style='Chartmuster',entries=['HALO'],
        history_loader=load, storage=store, clock=lambda:NOW,analyze=forbidden,decide=forbidden,entry_package=forbidden)
    assert p['signals_saved'] and p['rows'][0]['trading']['day']=='2026-11-06'
    assert calls==['HALO']
