from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import ast
import pandas as pd
import pytest
from test_analysis_position_mode import offline_engines
from modules import live_scan_batches as batches, provider_trace as trace


def reported_errors():
    return pd.DataFrame([{'Ticker':'SMSN','Fehler':'Yahoo chart endpoint HTTP 429',
        'Status':'Provider begrenzt · Lauf gestoppt','Temporär':True,'Rate-Limit':True}]+trace.blocked_rows(['SNDK','STX','TSM']))


def test_reported_smsn_masking_is_reproduced_and_fixed_without_relabeling_errors():
    errors=reported_errors();before=deepcopy(errors)
    selected=['SMSN','SNDK','STX','TSM']
    old=batches.completed_tickers(pd.DataFrame(),errors)
    assert [t for t in selected if t not in old]==['SMSN']
    accounted=batches.accounted_tickers(pd.DataFrame(),errors)
    assert list(accounted)==selected
    pd.testing.assert_frame_equal(errors,before)
    assert errors.loc[0,'Fehler']=='Yahoo chart endpoint HTTP 429'
    assert errors.loc[0,'Temporär']


@pytest.mark.parametrize('temporary',[True,False,None,float('nan')])
def test_accounting_preserves_any_existing_error_independent_of_retry_flag(temporary):
    errors=pd.DataFrame([{'Ticker':'SMSN','Fehler':'original failure','Temporär':temporary}])
    assert batches.accounted_tickers(pd.DataFrame(),errors)==('SMSN',)


def test_retry_checkpoint_semantics_are_unchanged():
    errors=pd.DataFrame([{'Ticker':'A','Temporär':True},{'Ticker':'B','Temporär':False}])
    live=pd.DataFrame([{'Ticker':'C'}])
    assert batches.completed_tickers(live,errors)==('C','B')
    assert batches.accounted_tickers(live,errors)==('C','A','B')
    assert batches.accounted_tickers(pd.DataFrame(),pd.DataFrame())==()


@pytest.mark.parametrize('failure',['Yahoo chart endpoint HTTP 429','Request timed out'])
def test_actual_final_controller_preserves_first_error_and_scan_metadata(failure):
    path=Path(__file__).parents[1]/'legacy_app.py';tree=ast.parse(path.read_text())
    # Execute the actual final bookkeeping block, not a rewritten approximation.
    def find_block(node):
        for _,value in ast.iter_fields(node):
            if isinstance(value,list):
                for index,child in enumerate(value):
                    if isinstance(child,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_accounted_final_v287b' for t in child.targets):
                        return value[index:index+6]
                    if isinstance(child,ast.AST):
                        found=find_block(child)
                        if found:return found
            elif isinstance(value,ast.AST):
                found=find_block(value)
                if found:return found
    block=find_block(tree);assert block
    errors=reported_errors();errors.loc[0,'Fehler']=failure
    env=dict(pd=pd,_live_scan_batches=batches,_working_live_df_v287b=pd.DataFrame(),
        _working_errors_v287b=errors,scan_tickers_v2844=['SMSN','SNDK','STX','TSM'])
    exec(compile(ast.Module(body=block,type_ignores=[]),'<actual final bookkeeping>','exec'),env)
    result=env['_working_errors_v287b']
    assert result.loc[result.Ticker=='SMSN','Fehler'].iloc[0]==failure
    assert not result['Fehler'].str.contains('weder Ergebnis').any()
    assert len(result)==4 and env['_missing_final_v287b']==[]
    plan=batches.build_scan_plan(env['scan_tickers_v2844'],'Alle Werte')
    meta=batches.build_scan_meta(plan,completed=env['_completed_final_v287b'],complete=True,batch_size=8)
    assert meta['complete'] and meta['completed_count']==4 and not meta['pending_tickers']
    # Finished bookkeeping does not turn an error into a successful analysis.
    assert env['_working_live_df_v287b'].empty and len(result)==4


def test_actual_full_batch_progress_counts_limit_and_skipped_tail(monkeypatch):
    from modules import live_monitor as lm
    calls=[]
    def analyze(**kw):
        from modules.provider_manager import MarketDataRateLimitError
        calls.append(kw['ticker']);raise MarketDataRateLimitError('429')
    monkeypatch.setattr(lm,'analyze_stock_live_cached_v2414',analyze,raising=False)
    monkeypatch.setattr(lm,'_v2414_market_bucket',lambda *_:1,raising=False)
    monkeypatch.setattr(lm,'st',SimpleNamespace(session_state={}))
    selected=['SMSN','SNDK','STX','TSM']
    live,errors=lm.build_live_watchlist_monitor_v212(selected)
    assert calls==['SMSN'] and batches.accounted_tickers(live,errors)==tuple(selected)
    assert errors.loc[errors.Ticker=='SMSN','Rate-Limit'].iloc[0]
    assert errors.loc[errors.Ticker=='SMSN','Fehler'].iloc[0]=='429'


def test_production_facade_uses_optimized_core_loader_not_only_fallback(offline_engines,monkeypatch):
    from modules.analysis_engine import analyze_stock as facade
    from modules.provider_manager import MarketDataProvider
    from modules import provider_trace as pt
    scope,df=offline_engines
    info=dict(scope['load_data']('AMAT')[1],targetMeanPrice=110.,earningsTimestamp=2_000_000_000)
    calls=[]
    class Raw:
        def get_info(self):calls.append('info');return dict(info)
        def __getattr__(self,key):calls.append(key);raise AssertionError('Complete data must not fetch extra supplements')
    class Primary:
        name='offline'
        def history(self,*a,**kw):calls.append('history');return df.copy()
        def ticker(self,*a):return Raw()
    p=MarketDataProvider(primary=Primary())
    monkeypatch.setattr(p,'resolve',lambda s:SimpleNamespace(provider_symbol=s,history_start=None))
    monkeypatch.setattr(p,'resolve_symbol',lambda s:s)
    monkeypatch.setattr(p,'_pace_request',lambda **kw:p.ensure_available())
    tree=ast.parse((Path(__file__).parents[1]/'analysis_core.py').read_text())
    real_load=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_data')
    real_load.decorator_list=[]
    scope.update(_market_provider=p,DATA_INPUT_POLICY='provider_load_v30.21cu')
    exec(compile(ast.Module(body=[real_load],type_ignores=[]),'<production core loader>','exec'),scope)
    def no_fallback(**kw):raise AssertionError('Must reach normal core')
    with pt.capture('AMAT') as packet:
        result=facade(ticker='AMAT',horizon='Swing (1-4 Wochen)',depot=20000,risk_pct=1.,override=0.,
            buy_in_override=0.,smart_money_default=False,strict_mode=False,
            core_engine=scope['analyze_stock'],legacy_engine=no_fallback)
    assert calls==['history','info']
    assert result['ticker']=='AMAT' and 'tradeability_score' in result
    assert any(e['kind']=='loader' and e['operation']=='analysis_core_v30.21cu' for e in packet['events'])


def test_core_and_fallback_share_optimized_statement_and_analyst_code():
    root=Path(__file__).parents[1]
    a=ast.parse((root/'analysis_core.py').read_text());b=ast.parse((root/'legacy_app.py').read_text())
    for name in ['derive_fundamentals_from_statements','extract_analyst_data']:
        af=next(n for n in a.body if isinstance(n,ast.FunctionDef) and n.name==name)
        bf=next(n for n in b.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(af,include_attributes=False)==ast.dump(bf,include_attributes=False)


def test_mixed_old_core_is_rejected_before_running_any_analysis():
    root=Path(__file__).parents[1];tree=ast.parse((root/'legacy_app.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='analyze_stock')
    def stale_core(**kw):raise AssertionError('Must not run old loader')
    env=dict(_core_analyze_stock=stale_core)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<legacy facade guard>','exec'),env)
    with pytest.raises(RuntimeError,match='analysis_core.py'):
        env['analyze_stock']('AMAT','Swing',20000,1.,0.,0.,False,False)


def test_empty_history_is_not_requested_three_times_before_fallback(monkeypatch):
    from modules import provider_manager as pm
    calls=[]
    class Primary:
        name='offline'
        def history(self,*a,**kw):calls.append('history');return pd.DataFrame()
        def download(self,*a,**kw):raise AssertionError('Recovered by raw chart')
    p=pm.MarketDataProvider(primary=Primary())
    monkeypatch.setattr(p,'resolve',lambda s:SimpleNamespace(provider_symbol=s,history_start=None))
    monkeypatch.setattr(p,'_pace_request',lambda **kw:p.ensure_available())
    recovered=pd.DataFrame({'Close':[100.]*60},index=pd.bdate_range(end='2026-11-20',periods=60))
    def raw(*a,**kw):calls.append('raw');return recovered
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',raw)
    actual=p.get_history('HALO',period='3y')
    assert calls==['history','raw'] and len(actual)==60
