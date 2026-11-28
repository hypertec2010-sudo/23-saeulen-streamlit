from copy import deepcopy
from pathlib import Path
import ast
import pandas as pd
import pytest
from modules.failed_scan_ui import candidates,requested_from_errors
from modules.live_scan_batches import merge_selective_refresh
from modules.provider_trace import blocked_rows


def errors():
    return pd.DataFrame([dict(Ticker='SMSN',Fehler='429',Status='Provider begrenzt · Lauf gestoppt',**{'Temporär':True,'Rate-Limit':True})]+blocked_rows(['SNDK','STX','TSM']))


def test_failed_values_are_candidates_without_any_live_result_rows():
    e=errors();before=deepcopy(e)
    c=candidates(e,['SMSN','SNDK','STX','TSM'])
    assert c.Ticker.tolist()==['SMSN','SNDK','STX','TSM'] and not c['🔄'].any()
    assert requested_from_errors(e,['SMSN','SNDK','STX','TSM'],['stx','TSM','AAPL','stx'])==['STX','TSM']
    pd.testing.assert_frame_equal(e,before)


def test_old_other_watchlist_errors_and_duplicate_rows_do_not_enter_selection():
    e=pd.concat([errors(),pd.DataFrame([dict(Ticker=' sndk ',Status='old',Fehler='old')])])
    assert candidates(e,['SNDK','STX']).Ticker.tolist()==['SNDK','STX']
    assert candidates(pd.DataFrame(),['SNDK']).empty


def test_successful_refresh_adds_missing_rows_and_preserves_other_errors_and_old_prices():
    base=pd.DataFrame([dict(Ticker='AMAT',Kurs=100.,**{'Scan-Zeit':'old'})])
    fresh=pd.DataFrame([dict(Ticker='SNDK',Kurs=200.,**{'Scan-Zeit':'new'}),dict(Ticker='STX',Kurs=150.,**{'Scan-Zeit':'new'}),dict(Ticker='TSM',Kurs=300.,**{'Scan-Zeit':'new'})])
    merged,remaining,success,failed=merge_selective_refresh(base,errors(),fresh,pd.DataFrame(),['SNDK','STX','TSM'])
    assert set(merged.Ticker)=={'AMAT','SNDK','STX','TSM'}
    assert remaining.Ticker.tolist()==['SMSN'] and remaining.iloc[0].Fehler=='429'
    assert set(success)=={'SNDK','STX','TSM'} and not failed
    assert merged.loc[merged.Ticker=='AMAT','Scan-Zeit'].iloc[0]=='old'


def ui(quarantine=False,cache=True):
    from streamlit.testing.v1 import AppTest
    script=f'''import streamlit as st
import pandas as pd
from modules.failed_scan_ui import render
render(st,pd.DataFrame({errors().to_dict('records')!r}),allowed=['SMSN','SNDK','STX','TSM'],identity='watchlist-test',quarantined={quarantine!r},cache_ready={cache!r})
'''
    return AppTest.from_string(script).run(timeout=20)


def test_actual_ui_marks_unrequested_and_queues_only_those_symbols_without_a_scan():
    app=ui();assert not app.exception
    assert 'v3021e_pending_selective_scan' not in app.session_state
    app.button[0].click().run()
    assert not app.exception and not app.button[1].disabled
    app.button[1].click().run()
    assert app.session_state['v3021e_pending_selective_scan']==['SNDK','STX','TSM']
    assert not app.exception


@pytest.mark.parametrize('quarantine,cache',[(True,True),(False,False)])
def test_user_can_mark_rows_but_cannot_trigger_when_blocked(quarantine,cache):
    app=ui(quarantine,cache);app.button[0].click().run()
    assert app.button[1].disabled and not app.exception
    assert 'v3021e_pending_selective_scan' not in app.session_state


def test_actual_pending_handler_accepts_failed_values_from_scan_scope_without_live_rows():
    # Exercise the production pending selection branch, not a substitute rescan route.
    tree=ast.parse((Path(__file__).parents[1]/'legacy_app.py').read_text())
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp)
        and any(isinstance(x,ast.Name) and x.id=='_pending_selective_v3021e' for x in ast.walk(n.test)))
    from types import SimpleNamespace
    class State(dict):
        def __setattr__(self,k,v):self[k]=v
    state=State()
    scope=dict(st=SimpleNamespace(session_state=state),live_screener_active_v271=True,cache_ok_v246=True,
        _pending_selective_v3021e=['SNDK','STX','TSM'],_provider_quarantine_active_v3021s=False,
        scan_tickers_v2844=['AMAT','SMSN','SNDK','STX','TSM'])
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual pending handler>','exec'),scope)
    assert scope['selective_live_run_v3021d'] and scope['selective_tickers_v3021d']==['SNDK','STX','TSM']


def test_unresolved_limit_pauses_auto_for_frames_or_restored_records():
    from modules.failed_scan_ui import pause_auto_after_limit
    assert pause_auto_after_limit({'live_errors':errors()})
    assert pause_auto_after_limit({'live_errors':errors().to_dict('records')})
    assert not pause_auto_after_limit({'live_errors':pd.DataFrame([dict(Ticker='X',Status='Timeout')])})
    assert not pause_auto_after_limit({})


@pytest.mark.parametrize('paused,manual,selective,quarantine,expected',[
    (True,False,False,False,False),(True,True,False,False,True),
    (True,False,True,False,False),(False,False,False,False,True),
    (True,True,False,True,False)])
def test_actual_fullscan_decision_respects_limit_pause_but_preserves_explicit_actions(paused,manual,selective,quarantine,expected):
    tree=ast.parse((Path(__file__).parents[1]/'legacy_app.py').read_text())
    assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='live_should_scan_v246' for x in n.targets))
    scope=dict(_provider_quarantine_active_v3021s=quarantine,selective_live_run_v3021d=selective,
        manual_live_run_v246=manual,run_live_monitor=False,live_screener_active_v271=True,
        live_auto_scan_enabled_v2842=True,native_refresh_due_v2415=True,
        reconnect_grace_active_v2842=False,_auto_failure_cooldown_v287b=False,
        _partial_grace_active_v3021d=False,cache_ok_v246=True,cache_stale_v246=True,
        _rate_failure_pause_cv=paused)
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),'<actual scan decision>','exec'),scope)
    assert scope['live_should_scan_v246'] is expected


@pytest.mark.parametrize('method',['get_history','get_history_light','get_info_bundle','get_ticker'])
def test_unresolved_bare_smsn_never_reaches_provider_or_pacing(monkeypatch,method):
    from modules.provider_manager import MarketDataProvider,MarketDataError
    from types import SimpleNamespace
    from unittest.mock import Mock
    p=MarketDataProvider(primary=SimpleNamespace(name='offline'))
    pace=Mock(side_effect=AssertionError('No network operation for unclear symbol'))
    monkeypatch.setattr(p,'_pace_request',pace)
    with pytest.raises(MarketDataError,match='Börsenplatz klären'):getattr(p,method)(' smsN ')
    pace.assert_not_called()
    assert not p.quarantine_state().active
    assert p.validate_symbol('SMSN.L')=='SMSN.L'  # No automatic substitution.


def test_unclear_symbol_is_local_error_and_other_watchlist_values_continue(monkeypatch):
    from modules import live_monitor as lm
    from modules.provider_manager import MarketDataProvider
    from types import SimpleNamespace
    calls=[]
    class Primary:
        name='offline'
        def history(self,ticker,**kw):calls.append(ticker);return pd.DataFrame({'Close':[100.]*60},index=pd.bdate_range(end='2026-11-26',periods=60))
    p=MarketDataProvider(primary=Primary())
    monkeypatch.setattr(p,'_pace_request',lambda **k:p.ensure_available())
    def analyze(**kw):p.get_history(kw['ticker'],period='3y');return {'ticker':kw['ticker']}
    monkeypatch.setattr(lm,'analyze_stock_live_cached_v2414',analyze,raising=False)
    monkeypatch.setattr(lm,'_v2414_market_bucket',lambda *_:1,raising=False)
    monkeypatch.setattr(lm,'build_professional_radar_decision_v18',lambda *a:{},raising=False)
    monkeypatch.setattr(lm,'_v212_monitor_status_from_decision',lambda r,*a,**k:dict(Ticker=r['ticker'],Ampel='⚪',__score=0,__prio=0))
    monkeypatch.setattr(lm,'_CONTEXT',{})
    monkeypatch.setattr(lm,'st',SimpleNamespace(session_state={}))
    frame,err=lm.build_live_watchlist_monitor_v212(['SMSN','SNDK','STX','TSM'])
    assert calls==['SNDK','STX','TSM'] and set(frame.Ticker)==set(calls)
    assert err.Ticker.tolist()==['SMSN'] and not err.iloc[0]['Rate-Limit']
    assert 'Börsenplatz klären' in err.iloc[0].Fehler and not p.quarantine_state().active
