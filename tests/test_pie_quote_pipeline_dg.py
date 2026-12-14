from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace
import json
import pandas as pd
import pytest
from test_setup_alert_crv_evidence import setup_alerts
from modules import pie_valuation as pv
from modules import live_monitor as lm
from modules import live_scan_batches as batches
from modules.live_screener_snapshot import dataframe_to_payload,dataframe_from_payload
from modules.short_term_trader import enrich_live_frame

NOW='2026-12-14T23:00Z'
DATE='2026-12-14'


def native():
    frame=pd.DataFrame({'Close':[100.,102.]},index=pd.to_datetime(['2026-12-11',DATE]))
    return dict(ticker='HALO',df=frame,info={'currency':'USD'},history_metadata={'fetched_at':NOW},price=999.,ccy='EUR')


def test_valuation_needs_no_chart_patterns_no_60_bars_and_no_ohlc():
    r=native();p={'available':False,'reason':'Mindestens 60 abgeschlossene Tageskerzen erforderlich.'}
    q=pv.build_quote(r,p,now=NOW)
    assert q['available'] and q['price']==102. and q['raw_currency']=='USD'
    assert q['basis_date']==DATE
    h=[{'Ticker':'HALO','Gruppe':'Technology','Stückzahl':1.23456789}]
    result=pv.value(h,[dict(Ticker='HALO',__pie_quote=q)],fx={'base_currency':'EUR','mode':'ecb','reference_date':DATE,'rates_to_base':{'USD':.9}},now=NOW)
    assert result['ok'] and result['total']==pytest.approx(1.23456789*102*.9)


def test_running_daily_price_is_excluded_and_raw_history_not_mutated():
    r=native();r['df'].loc[pd.Timestamp('2026-12-15')]=999.
    before=r['df'].copy(deep=True)
    q=pv.build_quote(r,now='2026-12-15T17:00Z')
    assert q['available'] and q['price']==102. and q['basis_date']==DATE
    pd.testing.assert_frame_equal(before,r['df'])


@pytest.mark.parametrize('bad',['old','duplicate','future','missing_currency','negative','unordered'])
def test_unusable_native_history_preserves_precise_reason_without_price_fallback(bad):
    r=native()
    if bad=='old':r['df']=r['df'].iloc[:1]
    elif bad=='duplicate':r['df']=pd.concat([r['df'],r['df'].iloc[-1:]])
    elif bad=='future':r['df'].loc[pd.Timestamp('2026-12-16')]=500.
    elif bad=='missing_currency':r['info']={}
    elif bad=='negative':r['df'].iloc[-1,0]=-1.
    elif bad=='unordered':r['df']=r['df'].iloc[::-1]
    q=pv.build_quote(r,now=NOW)
    assert not q['available'] and q['reason']
    with pytest.raises(ValueError,match=q['reason'].split(';')[0]):pv._mark('HALO',q,pd.Timestamp(NOW))


def test_pence_still_uses_provider_units_even_when_pattern_currency_is_wrong():
    r=native();r['ticker']='SHEL.L';r['info']['currency']='GBp';r['ccy']='GBP'
    q=pv.build_quote(r,{'currency':'GBP','available':False},now=NOW)
    assert q['available'] and q['raw_currency']=='GBp' and q['unit_scale']==.01


def test_missing_field_wrong_version_wrong_symbol_and_duplicate_are_distinguishable():
    with pytest.raises(ValueError,match='Kursfeld fehlt'):pv._mark('HALO',None,pd.Timestamp(NOW))
    with pytest.raises(ValueError,match='Format|format'):pv._mark('HALO',{'policy':'old'},pd.Timestamp(NOW))
    q=pv.build_quote(native(),now=NOW);q['ticker']='OTHER'
    with pytest.raises(ValueError,match='anderen Ticker'):pv._mark('HALO',q,pd.Timestamp(NOW))
    q=pv._quotes([{'Ticker':'HALO','__pie_quote':q},{'Ticker':'HALO','__pie_quote':q}])['HALO']
    with pytest.raises(ValueError,match='mehrfach'):pv._mark('HALO',q,pd.Timestamp(NOW))


def test_real_monitor_row_to_full_batch_history_enrichment_snapshot_and_value(monkeypatch,setup_alerts):
    scope=setup_alerts.__globals__
    for name in ['_v210_alert_price','_v210_alert_num']:
        monkeypatch.setattr(lm,name,scope[name],raising=False)
    monkeypatch.setattr(lm,'build_setup_alerts_v210',setup_alerts,raising=False)
    monkeypatch.setattr(lm,'get_current_berlin_time',lambda:datetime(2026,12,14,23),raising=False)
    monkeypatch.setattr(lm,'_v214_monitor_final_release_check',lambda *a:(False,[]),raising=False)
    monkeypatch.setattr(lm,'shorten_text',lambda v,n:str(v)[:n],raising=False)
    monkeypatch.setattr(lm,'_v232_is_current_baseline_source',lambda v:False,raising=False)
    # Lock only the builder clock, retaining its raw-data implementation.
    original=pv.build_quote
    monkeypatch.setattr(pv,'build_quote',lambda r,p=None:original(r,p,now=NOW))
    r=native();r.update(valid_trade_setup=False,trigger_status='Passiv',ma20=100.)
    d=dict(bucket='Starke Watchlist',grade='B',score=80,crv=2,crv_entry=2,
           crv_now_eligible=False,crv_entry_eligible=False,entry_zone='99 - 101',wave_invalidation='90')
    row=lm._v212_monitor_status_from_decision(r,d)
    assert row['__pie_quote']['available'] and not row['__chart_patterns']['available']
    class State(dict):
        __getattr__=dict.__getitem__
        __setattr__=dict.__setitem__
    monkeypatch.setattr(lm,'st',SimpleNamespace(session_state=State()))
    monkeypatch.setattr(lm,'_v227_load_persistent_live_history',lambda:({},[]))
    monkeypatch.setattr(lm,'_v227_save_persistent_live_history',lambda *a:None)
    monkeypatch.setattr(lm,'_v2416_log_event',lambda **kwargs:None,raising=False)
    frame=batches.sort_live_frame(pd.DataFrame([row]))
    frame,_=lm.apply_live_watchlist_status_history_v220(frame,watchlist_name='Pipeline')
    frame=enrich_live_frame(frame)
    restored=dataframe_from_payload(dataframe_to_payload(frame))
    h=[{'Ticker':'HALO','Gruppe':'Technology','Stückzahl':2.}]
    marked=pv.value(h,restored,currency='USD',now=NOW)
    assert marked['ok'] and marked['total']==204.


def test_diagnosis_shows_payload_failure_missing_scan_and_never_contains_holdings():
    h=[{'Ticker':s,'Gruppe':'Technology','Stückzahl':1234.} for s in ['HALO','MISSING']]
    p={'policy':pv.POLICY,'ticker':'HALO','available':False,'reason':'Native Kurswährung fehlt.'}
    report=pv.diagnose(h,[{'Ticker':'HALO','__pie_quote':p,'Kursdaten-Abruf':NOW}])
    assert report['rows'][0]['pie_quote']['reason']=='Native Kurswährung fehlt.'
    assert 'MISSING' in report['rows'][1]['Ticker']
    assert '1234' not in json.dumps(report) and 'Stückzahl' not in json.dumps(report)
