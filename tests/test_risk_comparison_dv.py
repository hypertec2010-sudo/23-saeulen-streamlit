from copy import deepcopy
from pathlib import Path
import ast
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from modules import risk_comparison as rc, risk_calculator as risk
from test_opportunities_dq import NOW, sample, empty
from test_opportunities_ds import fixture, COMBO
from test_radar_weighting_dt import hit
from test_shared_risk_basis import halo


def setup(t='HALO',lamp='🔴'):
    row=fixture(COMBO)
    row['Ticker']=t
    row['Ampel']=lamp
    row['__chart_patterns'].update(currency='USD',ticker=t)
    row['__risk_basis']=risk.build_analysis_risk_basis(dict(halo(True),ticker=t))
    return row


def test_candidate_rules_and_real_evidence():
    low=sample(ticker='LOW')
    stale=setup('OLD')
    stale['__chart_patterns']['stale']=True
    frame=pd.DataFrame([setup(),setup('WHITE','⚪'),low,setup('ERR'),stale,
                        dict(Ticker='GRN',Ampel='🟢'),dict(Ticker='YLW',Ampel='🟡')])
    original=deepcopy(frame.to_dict('records'))
    pool=rc.candidates(frame,pd.DataFrame({'Ticker':['err']}),empty(),NOW)
    assert [r['Ticker'] for _,r,c in pool]==['HALO','WHITE','GRN','YLW']
    assert pool[0][2]['priorities']['Swing']['tier']==4
    assert pool[-1][2]['plans']=={}
    assert not rc.candidates(pd.DataFrame([low,stale]),None,empty(),NOW)
    assert not rc.candidates(pd.DataFrame([setup(),setup()]),None,empty(),NOW)
    assert original[0]['__risk_basis']==frame.iloc[0]['__risk_basis']


def test_different_levels_and_unchanged_budget(monkeypatch):
    signals=[hit(0,2,1,1,110,97),hit(1,1,0,2,109,96),hit(2,0,2,3,118,92),
             hit(5,1,0,3,120,88),hit(9,2,2,6,180,60)]
    monkeypatch.setattr(rc.op,'inspect_row',lambda *a:([dict(date='2026-11-06',close=100)],60,signals,[]))
    r=setup()
    before=deepcopy(r)
    context=rc.evaluate(r,empty(),NOW)
    basis=r['__risk_basis']
    data=rc.compare(basis,context,50000,.5,12)
    assert [x['Variante'] for x in data]==['Klassisch','Kurzfrist','Swing']
    assert data[0]['Stop']==basis['stop']
    assert (data[1]['Einstieg'],data[1]['Stop'],data[1]['Ziel'])==(102,96,109)
    assert (data[2]['Einstieg'],data[2]['Stop'],data[2]['Ziel'])==(103,92,110)
    assert data[1]['CRV']==pytest.approx(7/6)
    assert data[2]['CRV']==pytest.approx(7/11)
    assert [x['Stück'] for x in data[1:]]==[41,22]
    for cap in (0,1,12):
        for x in rc.compare(basis,context,50000,.5,cap):
            assert x['Risiko']<=250 and (not cap or x['Positionswert']<=50000*cap/100)
    assert r==before


def test_missing_resistance_and_missing_signal():
    row=sample()
    context=rc.evaluate(row,empty(),NOW)
    basis=risk.build_analysis_risk_basis(halo())
    entries=rc.compare(basis,context,10000,1,10)
    assert entries[1]['Ziel'] is None and entries[1]['CRV'] is None
    assert entries[1]['Stück']==9 and entries[1]['Risiko']==27
    assert entries[0]['Ziel'] is not None
    del context['plans']['Swing']
    assert 'Stück' not in rc.compare(basis,context,10000,1,10)[2]
    assert rc.unit('GBp')=='GBX' and rc.unit('GBP')=='GBP'
    assert rc.quote_unit({'Ticker':'SHEL.L','__risk_basis':{'currency':'GBp'}})=='GBX'


def test_modes_keep_one_budget_and_table():
    app=AppTest.from_string("""
import streamlit as st
from test_risk_comparison_dv import *
r=setup()
c=rc.evaluate(r,empty(),NOW)
risk.render_snapshot_calculator(st,r,currency='USD',comparison=c)
""").run(timeout=20)
    assert not app.exception and app.dataframe[0].value.Variante.tolist()==['Klassisch','Kurzfrist','Swing']
    app.number_input(key='risk_bv_account').set_value(10000.).run()
    app.number_input(key='risk_bv_risk').set_value(1.).run()
    app.number_input(key='risk_bv_cap').set_value(10.).run()
    baseline=app.dataframe[0].value.copy()
    for mode in ('Kurzfrist','Swing','ATR-Vergleich','Manuelles Szenario','Analysewerte (Standard)'):
        app.selectbox[0].select(mode).run()
        assert not app.exception
        pd.testing.assert_frame_equal(app.dataframe[0].value,baseline)
        assert app.number_input(key='risk_bv_risk').value==1
        assert app.number_input(key='risk_bv_cap').value==10
        assert app.number_input(key='risk_bv_account').value==10000
        if mode in ('Kurzfrist','Swing'):
            assert next(m.value for m in app.metric if m.label=='Stückzahl')=='9'


def test_currency_conflict():
    app=AppTest.from_string("""
import streamlit as st
from test_risk_comparison_dv import *
r=setup()
risk.render_snapshot_calculator(st,r,currency='EUR',comparison=rc.evaluate(r,empty(),NOW))
""").run(timeout=20)
    assert not app.exception and not app.metric and 'Kurseinheiten' in app.warning[0].value


def test_page_uses_full_pool_and_runs_without_provider():
    source=(Path(__file__).resolve().parents[1]/'legacy_app.py').read_text()
    branch=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.If)
                and ast.unparse(n.test)=="cockpit_area == '📐 Risiko-Rechner'")
    script="""
import streamlit as st
from unittest.mock import patch
from test_risk_comparison_dv import *
import re
APP_VERSION='v30.21dv'
_risk_module=risk
_v2410_infer_quote_currency=risk._v2410_infer_quote_currency
_storage_v280=None
selected_watchlist_name,monitor_style,live_monitor_horizon='W','Leader','Swing'
_decision_queue_source_v309=pd.DataFrame([setup(),setup('GRN','🟢')])
live_df=_decision_queue_source_v309.tail(1)
_live_errors_df=pd.DataFrame()
from modules import trade_watch_ui
original=rc.op.inspect_row
with patch.object(rc.op,'read',return_value=('key',empty())), patch.object(rc.op,'inspect_row',side_effect=lambda r,b,n:original(r,b,NOW)), patch.object(trade_watch_ui,'render_capture'):
"""
    from textwrap import indent
    script+=indent('\n'.join(ast.unparse(stmt) for stmt in branch.body),'    ')
    app=AppTest.from_string(script).run(timeout=20)
    assert not app.exception
    assert 'HALO' in app.selectbox[0].options[0] and len(app.selectbox[0].options)==2
    assert app.warning and len(app.dataframe[0].value)==3
