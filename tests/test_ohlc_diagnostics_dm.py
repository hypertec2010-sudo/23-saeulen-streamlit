import json
from copy import deepcopy
import pandas as pd
import pytest
from modules.support_map import build_support_map
from modules.early_reversal import build_early_reversal, fields
from test_support_map_ck import result, NOW


@pytest.mark.parametrize('column,value,problem',[
    ('Open',112.,'Open über High'),('Close',112.,'Close über High'),
    ('Low',112.,'Low über High'),('Open',108.,'Open unter Low'),
    ('Close',108.,'Close unter Low'),('High',float('inf'),'High fehlt/ist nicht endlich'),
    ('Low',float('nan'),'Low fehlt/ist nicht endlich'),('Open',0.,'Open ist nicht positiv'),
])
def test_invalid_candle_identified_and_remains_blocked(column,value,problem):
    r=result();r['df'].iloc[100,r['df'].columns.get_loc(column)]=value
    before=r['df'].copy(deep=True)
    p=build_support_map(r,now=NOW)
    assert not p['available'] and not p['zones']
    d=p['ohlc_diagnostics'];sample=d['samples'][0]
    assert d['invalid_count']==1 and d['checked_bars']==150
    assert sample['date']==r['df'].index[100].date().isoformat()
    assert problem in sample['problems'] and problem in p['reason']
    json.dumps(p,allow_nan=False)
    pd.testing.assert_frame_equal(before,r['df'])


def test_old_invalid_bar_still_blocks_and_samples_are_bounded():
    r=result(n=600)
    for i in [90,100,200,300,400]:r['df'].iloc[i,r['df'].columns.get_loc('Close')]=120.
    p=build_support_map(r,now=NOW);d=p['ohlc_diagnostics']
    assert not p['available'] and d['invalid_count']==5 and len(d['samples'])==3
    assert d['checked_bars']==520
    assert d['samples'][0]['date']==r['df'].index[90].date().isoformat()


def test_tiny_inconsistency_is_reported_without_guessing_rounding_cause():
    r=result();r['df'].iloc[100,r['df'].columns.get_loc('Close')]=111.+1e-12
    p=build_support_map(r,now=NOW)
    assert not p['available']
    assert p['ohlc_diagnostics']['samples'][0]['values']['Close']>111.


def test_invalid_running_day_and_invalid_outside_window_are_not_newly_used():
    r=result(n=600);r['df'].iloc[1,r['df'].columns.get_loc('Low')]=float('nan')
    assert build_support_map(r,now=NOW)['available']
    r['df'].loc[pd.Timestamp('2026-11-09')]=[1.,0.,0.,2.,1.]
    p=build_support_map(r,now='2026-11-09T15:00Z')
    assert p['available'] and 'ohlc_diagnostics' not in p


def test_diagnostic_propagates_to_screener_without_false_positive_signal():
    r=result();r['df'].iloc[100,r['df'].columns.get_loc('Close')]=120.
    p=build_support_map(r,now=NOW);before=deepcopy(p)
    e=build_early_reversal(r,now=NOW,daily_context=p)
    assert e['state']=='unavailable' and not e['available']
    assert e['ohlc_diagnostics']==p['ohlc_diagnostics']
    assert 'Close über High' in fields(e)['Früh-Grund']
    assert not e['families'] and p==before


def test_actual_unavailable_ui_exposes_diagnostic_download():
    from streamlit.testing.v1 import AppTest
    script='''import streamlit as st
from modules.early_reversal_ui import render_package
from modules.early_reversal import build_early_reversal
from test_support_map_ck import result, NOW
r=result();r['df'].iloc[100,r['df'].columns.get_loc('Close')]=120.
render_package(st,build_early_reversal(r,now=NOW))
'''
    app=AppTest.from_string(script).run(timeout=20)
    assert not app.exception
    assert 'Close über High' in app.info[0].value
    table=app.dataframe[0].value
    assert table.iloc[0]['Close']==120. and 'Close über High' in table.iloc[0]['Fehler']
