import json
import numpy as np
import pandas as pd
import pytest
from modules.support_map import build_support_map
from modules.early_reversal import build_early_reversal, fields
from modules.chart_patterns import build_chart_patterns
from modules.pattern_relevance import assess
from modules.chart_summary import build_summary
from modules.pie_regime import classify
from test_support_map_ck import result, NOW
from test_setup_alert_crv_evidence import setup_alerts


def missing_day(n=150):
    r=result(n=n)
    r['df'].loc[r['df'].index[-1],['Open','High','Low','Close']]=np.nan
    return r


def test_complete_missing_tail_is_historical_without_altering_source():
    r=missing_day(n=600);before=r['df'].copy(deep=True)
    p=build_support_map(r,now=NOW)
    assert p['available'] and p['stale'] and p['bars']==519
    assert p['missing_tail_dates']==['2026-11-06']
    assert p['basis_date']=='2026-11-05' and p['expected_date']=='2026-11-06'
    assert 'Tagesdaten fehlen' in p['reason'] and not p.get('ohlc_diagnostics')
    assert p['chart'][-1]['date']=='2026-11-05'
    json.dumps(p,allow_nan=False)
    pd.testing.assert_frame_equal(before,r['df'])


def test_empty_tail_never_grants_current_reversal_pattern_or_pie_signal():
    r=missing_day();p=build_support_map(r,now=NOW)
    patterns=build_chart_patterns(r,now=NOW,daily_context=p)
    e=build_early_reversal(r,now=NOW,daily_context=p,pattern_package=patterns)
    assert patterns['available'] and patterns['stale']
    assert all(not assess(patterns,x,'Kurzfristig')['eligible'] for x in patterns['patterns'])
    assert e['available'] and e['state']=='stale' and 'Tagesdaten fehlen' in fields(e)['Früh-Grund']
    assert e['confirmation'] is None and e['invalidation'] is None
    pie=classify({'Ticker':'HALO','__chart_patterns':patterns,'__early_reversal':e},now=NOW)
    assert not pie['fresh'] and pie['state']=='unknown'
    summary=build_summary(r,now=NOW)
    assert summary['available'] and summary['stale']


@pytest.mark.parametrize('bad',['partial','zero','infinity','text','interior'])
def test_only_truly_empty_trailing_ohlc_rows_are_excluded(bad):
    r=missing_day();f=r['df'];last=f.index[-1]
    if bad=='partial':f.loc[last,'Open']=100.
    elif bad=='zero':f.loc[last,['Open','High','Low','Close']]=0.
    elif bad=='infinity':f.loc[last,['Open','High','Low','Close']]=np.inf
    elif bad=='text':
        r['df']=f.astype({'Open':object,'High':object,'Low':object,'Close':object})
        r['df'].loc[last,['Open','High','Low','Close']]='missing'
    else:
        f.loc[f.index[-10],['Open','High','Low','Close']]=np.nan
    p=build_support_map(r,now=NOW)
    assert not p['available'] and p['ohlc_diagnostics']['invalid_count']>=1


def test_multiple_missing_tail_rows_and_short_remaining_history():
    r=missing_day()
    r['df'].loc[r['df'].index[-3:],['Open','High','Low','Close']]=np.nan
    p=build_support_map(r,now=NOW)
    assert p['available'] and p['stale'] and len(p['missing_tail_dates'])==3
    r=result(n=60,points=[])
    r['df'].loc[r['df'].index[-1],['Open','High','Low','Close']]=np.nan
    p=build_support_map(r,now=NOW)
    assert not p['available'] and '60' in p['reason']


def test_no_complete_rows_is_unavailable_without_exception():
    r=result();r['df'].loc[:,['Open','High','Low','Close']]=np.nan
    assert not build_support_map(r,now=NOW)['available']


def test_restored_expected_candle_removes_stale_status():
    r=missing_day();p=build_support_map(r,now=NOW)
    assert p['stale']
    r['df'].loc[r['df'].index[-1],['Open','High','Low','Close']]=[110.,111.,109.,110.]
    p=build_support_map(r,now=NOW)
    assert p['available'] and not p['stale'] and 'missing_tail_dates' not in p


def test_running_empty_candle_does_not_make_complete_previous_day_stale():
    r=result();r['df'].loc[pd.Timestamp('2026-11-09')]=[np.nan,np.nan,np.nan,np.nan,0.]
    p=build_support_map(r,now='2026-11-09T15:00Z')
    assert p['available'] and not p['stale'] and 'missing_tail_dates' not in p


def test_exact_reported_december_22_missing_row_is_explained():
    r=result(end='2026-12-22',points=[])
    r['df'].loc[r['df'].index[-1],['Open','High','Low','Close']]=np.nan
    p=build_support_map(r,now='2026-12-23T12:00Z')
    e=build_early_reversal(r,now='2026-12-23T12:00Z',daily_context=p)
    assert p['basis_date']=='2026-12-21' and p['expected_date']=='2026-12-22'
    assert e['state']=='stale' and '2026-12-22' in e['reason'] and '2026-12-21' in e['reason']


def test_monitor_rebuilds_old_unavailable_package_and_keeps_stale_in_snapshot(monkeypatch,setup_alerts):
    from datetime import datetime
    from modules import live_monitor as lm, support_map as sm
    from modules.early_reversal import POLICY
    from modules.live_screener_snapshot import dataframe_to_payload, dataframe_from_payload
    scope=setup_alerts.__globals__
    for name in ['_v210_alert_price','_v210_alert_num']:
        monkeypatch.setattr(lm,name,scope[name],raising=False)
    monkeypatch.setattr(lm,'build_setup_alerts_v210',setup_alerts,raising=False)
    monkeypatch.setattr(lm,'get_current_berlin_time',lambda:datetime(2026,12,23,12),raising=False)
    monkeypatch.setattr(lm,'_v214_monitor_final_release_check',lambda *a:(False,[]),raising=False)
    monkeypatch.setattr(lm,'shorten_text',lambda v,n:str(v)[:n],raising=False)
    monkeypatch.setattr(lm,'_v232_is_current_baseline_source',lambda v:False,raising=False)
    monkeypatch.setattr(sm,'utc',lambda value=None:pd.Timestamp('2026-12-23T12:00Z'))
    r=result(end='2026-12-22',points=[])
    r['df'].loc[r['df'].index[-1],['Open','High','Low','Close']]=np.nan
    r.update(valid_trade_setup=False,trigger_status='Passiv',ma20=100.,
             early_reversal_pkg=dict(policy=POLICY,basis_date='',state='unavailable',available=False,reason='Ungültige OHLC-Werte.'))
    d=dict(bucket='Starke Watchlist',grade='B',score=80,crv=2,crv_entry=2,
           crv_now_eligible=False,crv_entry_eligible=False,entry_zone='99 - 101',wave_invalidation='90')
    row=lm._v212_monitor_status_from_decision(r,d)
    assert row['__early_reversal']['state']=='stale'
    assert '2026-12-22' in row['Früh-Grund']
    restored=dataframe_from_payload(dataframe_to_payload(pd.DataFrame([row])))
    assert restored.iloc[0]['__early_reversal']['state']=='stale'
