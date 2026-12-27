from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from modules import live_priorities as live, opportunities as op
from modules.storage.manager import StorageManager
from modules.storage.local_backend import LocalJsonBackend
from test_opportunities_dq import NOW, SCOPE, sample
from test_radar_weighting_dt import hit


def fixtures():
    display=pd.DataFrame({'Ticker':['NONE','RED','WHITE','FAIL'],
                          'Ampel':['🟢','🔴','⚪','🟡'],'Priorität':['alt']*4},index=[9,2,7,5])
    ratings={'NONE':live.assess('NONE',99,[]),
             'RED':live.assess('RED',10,[hit(1,2),hit(5,2),hit(6,1,0),hit(9,2,0)]),
             'WHITE':live.assess('WHITE',70,[hit(2,0),hit(3,0),hit(0),hit(6,0)])}
    return display,ratings


def test_independent_horizons_stable_view_and_missing():
    raw,ratings=fixtures()
    before=raw.copy()
    main=live.view(raw,ratings)
    assert main.Ticker.tolist()==raw.Ticker.tolist()
    assert main.Kurzfrist.tolist()==['⚪ Nachrangig · 0','🟢 Erhöht · 2','🟡 Beobachten · 1','–']
    assert main.Swing.tolist()[2]=='🟣 Sehr hoch · 4'
    assert live.view(raw,ratings,live.ORDER[1]).Ticker.tolist()==['RED','WHITE','NONE','FAIL']
    assert live.view(raw,ratings,live.ORDER[2]).Ticker.tolist()==['WHITE','RED','NONE','FAIL']
    assert live.view(raw,ratings,short='Ab Erhöht').Ticker.tolist()==['RED']
    assert live.view(raw,ratings,swing='Mindestens zwei Gruppen').Ticker.tolist()==['WHITE']
    assert live.view(raw,ratings,short='Ab Erhöht',swing='Ab Hoch').empty
    assert live.view(raw,ratings,short='Nicht prüfbar').Ticker.tolist()==['FAIL']
    assert live.view(raw,ratings,swing='Nur ohne Hinweis').Ticker.tolist()==['NONE']
    pd.testing.assert_frame_equal(raw,before)
    assert main.Priorität.tolist()==['alt']*4


def test_selective_capture_dedupe_and_outcomes(tmp_path,monkeypatch):
    storage=StorageManager(user_id='test',local_backend=LocalJsonBackend(tmp_path))
    st=SimpleNamespace(warning=pytest.fail)
    original=op.record
    monkeypatch.setattr(op,'record',lambda b,r,n:original(b,r,NOW))
    a=sample()
    b=sample(ticker='ABC')
    b['__chart_patterns']['chart'][-1].update(open=100.,low=99.,close=100.)
    df=pd.DataFrame([a,b,sample(ticker='XYZ')])
    op.capture(st,storage,SCOPE,df,errors=pd.DataFrame({'Ticker':['XYZ']}))
    def history():return op.read(storage,SCOPE,True)[1][live.KEY]
    first=history()
    assert len(first)==2 and first['ABC|2026-11-06']['short']==[0,0]
    assert first['HALO|2026-11-06']['short']==[2,1]
    assert first['HALO|2026-11-06']['swing']==[1,1]
    op.capture(st,storage,SCOPE,pd.DataFrame([sample(ticker='ABC')]),['ABC'])
    assert history()==first
    later=sample('2026-11-09')
    later['__chart_patterns']['chart'][-2]=deepcopy(a['__chart_patterns']['chart'][-1])
    later['__chart_patterns']['chart'][-1].update(open=101.,low=100.,high=103.,close=102.)
    monkeypatch.setattr(op,'record',lambda b,r,n:original(b,r,pd.Timestamp('2026-11-09T23:00Z')))
    op.capture(st,storage,SCOPE,pd.DataFrame([later,sample('2026-11-09','ABC')]),['HALO'])
    hist=history()
    assert len(hist)==3 and hist['ABC|2026-11-06']['results']=={}
    groups,rows=live.report(hist,'short',1,10)
    assert sum(r['Auswertbar'] for r in groups)==1
    assert next(r for r in rows if r['Netto %'] is not None)['Netto %']==pytest.approx(100*(102/100.8-1)-.1)
    assert all(r['Median netto %'] is None for r in live.report(hist,'short',5,0)[0])
    json.dumps(hist,allow_nan=False)
    assert live.KEY not in op.read(storage,('Other','Charttechnik','Swing'))[1]


def test_stale_data_not_recorded_and_radar_separate():
    b=dict(scores={},events={},live_weight_du={})
    op.record(b,[sample('2026-11-05')],NOW)
    assert b[live.KEY]=={}
    radar=dict(scores={},events={})
    op.record(radar,[sample()],NOW)
    assert live.KEY not in radar


def test_streamlit_sort_filters_and_selection():
    app=AppTest.from_string("""
import streamlit as st
from test_live_priorities_du import fixtures,live
from modules.selection_editor import prepare_selection_editor
from modules.live_scan_batches import selected_tickers_from_editor
raw,ratings=fixtures()
shown=live.controls(st,raw,ratings)
shown['🔄']=shown.Ticker.isin(st.session_state.get('chosen',['RED']))
shown,key=prepare_selection_editor(st.session_state,shown,selection_column='🔄',state_key='chosen',widget_key='test')
edited=st.data_editor(shown,key=key,disabled=[c for c in shown if c!='🔄'])
st.session_state.chosen=list(selected_tickers_from_editor(edited))
""").run(timeout=20)
    assert not app.exception
    app.selectbox(key='du_order').select('Kurzfrist zuerst').run()
    assert app.dataframe[0].value.iloc[0]['Ticker']=='RED'
    assert app.session_state.chosen==['RED']
    app.selectbox(key='du_order').select('Swing zuerst').run()
    assert app.dataframe[0].value.iloc[0]['Ticker']=='WHITE'
    assert app.session_state.chosen==['RED']
    app.selectbox(key='du_short').select('Ab Erhöht').run()
    assert app.dataframe[0].value.Ticker.tolist()==['RED']
    app.selectbox(key='du_swing').select('Ab Hoch').run()
    assert not app.exception and app.session_state.chosen==[] and app.info


def test_failed_in_display_priorities_and_zero_only_outcomes():
    app=AppTest.from_string("""
import streamlit as st
from unittest.mock import patch
from test_live_priorities_du import *
r=sample()
r['__chart_patterns']['chart'][-1].update(open=100.,low=99.,close=100.)
b=dict(events={},scores={},live_weight_du={})
op.record(b,[r],NOW)
with patch.object(op,'read',return_value=('key',b)),patch.object(op,'validated',return_value=(r['__chart_patterns']['chart'],r[op.KEY])):
    ratings=op.render(st,None,SCOPE,pd.DataFrame([r,sample(ticker='FAIL')]),pd.DataFrame({'Ticker':['FAIL']}))
    st.session_state.summary=ratings
""").run(timeout=20)
    assert not app.exception and list(app.session_state.summary)==['HALO']
    app.checkbox(key='du_results').check().run()
    app.radio(key='du_profile').set_value('Swing').run()
    app.checkbox(key='du_details').check().run()
    assert not app.exception and app.dataframe[-1].value.Gruppen.tolist()==[0]


def test_actual_desktop_and_mobile_wiring():
    s=Path(__file__).resolve().parents[1].joinpath('legacy_app.py').read_text()
    assert '_live_priorities_du = _render_dq(' in s
    assert '"Ampel", "Ticker", "Kurzfrist", "Swing", "Name"' in s
    assert 'mobile-label">Kurzfrist' in s and 'mobile-label">Swing' in s
    assert s.index('live_display_df = _priority_controls_du(')<s.index('_desktop_rescan_editor_v3021e = ')
