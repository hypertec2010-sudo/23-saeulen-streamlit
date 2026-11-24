from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import ast
import json
import pandas as pd
import numpy as np
import pytest
from modules import provider_trace as trace
from modules.provider_manager import MarketDataProvider,MarketDataRateLimitError

ROOT=Path(__file__).parents[1]


def load_functions(path,names):
    tree=ast.parse(path.read_text());nodes=[]
    for n in tree.body:
        if isinstance(n,ast.FunctionDef) and n.name in names:
            n.decorator_list=[];nodes.append(n)
    env=dict(pd=pd,np=np)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return env

FIELDS=['currentRatio','debtToEquity','earningsGrowth','freeCashflow','grossMargins','operatingCashflow','operatingMargins','profitMargins','quickRatio','returnOnAssets','returnOnEquity','revenueGrowth']


class Statements:
    def __init__(self):self.calls=[]
    def __getattr__(self,name):
        self.calls.append(name)
        return pd.DataFrame({pd.Timestamp('2025-12-31'):[100,20,10,30,2,200,100,60,30,10,50,20,15],
                             pd.Timestamp('2024-12-31'):[90,18,9,28,1.8,180,90,50,25,9,40,18,13]},
            index=['Total Revenue','Operating Income','Net Income','Gross Profit','Diluted EPS','Total Assets','Stockholders Equity','Current Assets','Current Liabilities','Inventory','Total Debt','Operating Cash Flow','Free Cash Flow'])


@pytest.fixture(scope='module')
def funcs():
    names={'derive_fundamentals_from_statements','extract_analyst_data','first_existing_row','latest_valid','previous_valid','normalize_missing'}
    new=load_functions(ROOT/'legacy_app.py',names)
    # Saved reference to the pre-optimization function is embedded in this test file below.
    old_tree=ast.parse((ROOT/'legacy_app.py').read_text())
    fn=next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name=='derive_fundamentals_from_statements')
    old=deepcopy(fn)
    # Remove only the proven conditional fetch guards for equivalence comparison.
    old.body=[n for n in old.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Call) and isinstance(n.test.func,ast.Name) and n.test.func.id=='all')]
    for n in ast.walk(old):
        if isinstance(n,ast.Assign) and isinstance(n.value,ast.IfExp):n.value=n.value.body
    old.name='old_derive';ast.fix_missing_locations(old)
    exec(compile(ast.Module(body=[old],type_ignores=[]),'<unconditional reference>','exec'),new)
    return new


@pytest.mark.parametrize('missing',[None]+FIELDS)
def test_conditional_statement_fetch_preserves_filled_values(funcs,missing):
    info={k:.2 for k in FIELDS}
    if missing:info.pop(missing)
    a=Statements();b=Statements()
    expected=funcs['old_derive'](a,info)
    actual=funcs['derive_fundamentals_from_statements'](b,info)
    assert actual==expected and info=={k:.2 for k in FIELDS if k!=missing}
    assert 'quarterly_cashflow' not in b.calls
    if missing is None:assert b.calls==[]
    if missing in {'operatingCashflow','freeCashflow'}:assert b.calls==['cashflow']
    if missing in {'currentRatio','quickRatio','debtToEquity'}:assert b.calls==['balance_sheet','quarterly_balance_sheet']
    if missing in {'earningsGrowth','revenueGrowth','profitMargins','operatingMargins','grossMargins'}:assert b.calls==['income_stmt','quarterly_income_stmt']


def test_missing_all_fields_still_fetches_required_groups(funcs):
    a=Statements();b=Statements()
    assert funcs['derive_fundamentals_from_statements'](a,{})==funcs['old_derive'](b,{})
    assert len(a.calls)==5


def test_complete_analyst_data_needs_no_recommendation_request(funcs):
    info=dict(recommendationMean=2.,numberOfAnalystOpinions=10,recommendationKey='buy',targetMeanPrice=110)
    class NoFetch:
        def __getattr__(self,name):raise AssertionError('Already complete')
    assert funcs['extract_analyst_data'](NoFetch(),info)==info


def test_trace_real_history_and_info_cache_and_rate_limit(monkeypatch):
    class Raw:
        def get_info(self):return {'targetMeanPrice':110}
    class Primary:
        name='fake'
        def __init__(self):self.fail=False
        def ticker(self,s):return Raw()
        def history(self,s,**kw):
            if self.fail:raise MarketDataRateLimitError('429 SECRET_URL_COOKIE_TOKEN')
            return pd.DataFrame({'Close':[100.]},index=pd.DatetimeIndex(['2026-11-20']))
    primary=Primary();p=MarketDataProvider(primary=primary)
    monkeypatch.setattr(p,'resolve',lambda s:SimpleNamespace(provider_symbol=s,history_start=None))
    monkeypatch.setattr(p,'resolve_symbol',lambda s:s)
    monkeypatch.setattr('modules.provider_manager.time.sleep',lambda s:None)
    with trace.capture('HALO') as packet:
        p.get_history_light('HALO',period='3y');p.get_history_light('HALO',period='3y')
        p.get_info_bundle('HALO');p.get_info_bundle('HALO')
        primary.fail=True
        with pytest.raises(MarketDataRateLimitError):p.get_history_light('AAPL',period='3y')
    assert packet['operations']==3 and packet['cache_hits']==2
    assert next(e for e in packet['events'] if e['kind']=='rate_limited')['operation']=='history_light'
    assert 'SECRET_URL_COOKIE_TOKEN' not in json.dumps(packet)
    with trace.capture('OTHER') as other:pass
    assert other['events']==[] and other['operations']==0


def test_live_monitor_stops_after_first_limit_preserves_tail_status(monkeypatch):
    from modules import live_monitor as lm
    calls=[]
    def analyze(**kwargs):calls.append(kwargs['ticker']);raise MarketDataRateLimitError('429')
    monkeypatch.setattr(lm,'analyze_stock_live_cached_v2414',analyze,raising=False)
    monkeypatch.setattr(lm,'_v2414_market_bucket',lambda *_:1,raising=False)
    monkeypatch.setattr(lm,'st',SimpleNamespace(session_state={}))
    frame,errors=lm.build_live_watchlist_monitor_v212(['HALO','AAPL','MSFT'])
    assert frame.empty and calls==['HALO'] and errors['Ticker'].tolist()==['HALO','AAPL','MSFT']
    assert trace.has_limit(errors) and errors.iloc[1]['Status']=='Nicht angefragt (Provider-Sperre)'
    assert lm.st.session_state[trace.KEY][0]['status']=='rate_limited'


@pytest.mark.parametrize('mode',['full','selective','retry'])
def test_actual_controller_loops_do_not_continue_after_limit(mode):
    from modules import live_scan_batches as batches
    from unittest.mock import Mock
    tree=ast.parse((ROOT/'legacy_app.py').read_text())
    target={'full':'_batch_no_v287b','selective':'_partial_batch_no_v3021d','retry':'_retry_round_v287b'}[mode]
    loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
              and any(isinstance(x,ast.Name) and x.id==target for x in n.target.elts))
    errors=pd.DataFrame([{'Ticker':'A','Fehler':'429','Status':'Provider begrenzt','Temporär':True,'Rate-Limit':True}])
    calls=[]
    def scan(tickers,**kwargs):calls.append(tickers);return pd.DataFrame(),errors
    frame=pd.DataFrame();progress=Mock()
    env=dict(pd=pd,_live_scan_batches=batches,build_live_watchlist_monitor_v212=scan,
        monitor_style='Ausgewogen',live_monitor_horizon='Swing',current_watchlist_meta_by_ticker={},
        _partial_meta_by_ticker_v3021d={},_analysis_bucket_override_v287b='manual-test',
        _partial_refresh_token_bw='selective-test',_per_ticker_pause_v287b=0,
        _batches_v287b=[['A','B'],['C']],_partial_batches_v3021d=[['A','B'],['C']],
        _working_live_df_v287b=frame,_working_errors_v287b=errors if mode=='retry' else frame,
        _partial_df_v3021d=frame,_partial_errors_v3021d=frame,
        _progress_v2844=progress,_partial_progress_v3021d=progress,
        _progress_text_v2844=progress,_partial_progress_text_v3021d=progress,
        scan_tickers_v2844=['A','B','C'],_partial_selected_v3021d=['A','B','C'],_batch_size_v287b=2,
        time=SimpleNamespace(sleep=lambda *_:None))
    names={'_v287b_ticker_set','_v287b_drop_tickers','_v287b_replace_attempt_errors','_v287b_transient_tickers'}
    helpers=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=helpers,type_ignores=[]),'<controller helpers>','exec'),env)
    exec(compile(ast.Module(body=[loop],type_ignores=[]),'<actual controller loop>','exec'),env)
    assert calls==([] if mode=='retry' else [['A','B']])
    if mode!='retry':
        result=env['_working_errors_v287b' if mode=='full' else '_partial_errors_v3021d']
        assert 'C' in result['Ticker'].tolist()
        assert result.loc[result.Ticker=='C','Status'].iloc[0]=='Nicht angefragt (Provider-Sperre)'


def test_trace_display_and_download_are_passive():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string('''import streamlit as st
from modules.provider_trace import capture,note,append_session,render
with capture('HALO') as item:note('request',symbol='HALO',operation='info')
item['status']='ok'
append_session(st,item)
render(st)
''').run(timeout=20)
    assert not app.exception and app.dataframe[0].value.iloc[0]['Provideroperationen']==1
    assert len(app.get('download_button'))==1


def test_raw_chart_fallback_does_not_try_second_host_after_429(monkeypatch):
    from modules import provider_manager as pm
    calls=[]
    def response(*args,**kwargs):calls.append(1);return SimpleNamespace(status_code=429)
    monkeypatch.setattr(pm.requests,'get',response)
    with pytest.raises(MarketDataRateLimitError):pm._raw_yahoo_chart_history('HALO',period='3y')
    assert len(calls)==1


def test_partial_history_does_not_hide_fallback_429_or_continue_download(monkeypatch):
    from modules import provider_manager as pm
    calls=[]
    class Primary:
        name='fake'
        def history(self,*args,**kwargs):calls.append('history');return pd.DataFrame({'Close':[100.]*5},index=pd.bdate_range(end='2026-11-20',periods=5))
        def download(self,*args,**kwargs):calls.append('download');raise AssertionError('Must stop')
    p=MarketDataProvider(primary=Primary())
    monkeypatch.setattr(p,'resolve',lambda s:SimpleNamespace(provider_symbol=s,history_start=None))
    monkeypatch.setattr(pm.time,'sleep',lambda *_:None)
    def raw(*a,**k):calls.append('raw');raise MarketDataRateLimitError('429')
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',raw)
    with trace.capture('HALO') as packet:
        with pytest.raises(MarketDataRateLimitError):p.get_history('HALO',period='3y')
    assert calls==['history','raw'] and p.quarantine_state().active
    assert any(e['kind']=='rate_limited' for e in packet['events'])
