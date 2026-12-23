import numpy as np
import pandas as pd
import pytest
from modules import provider_manager as pm, chart_markets as cm
from modules.early_reversal import build_early_reversal
from modules.support_map import build_support_map


def history(empty=False):
    f=pd.DataFrame({'Open':100.,'High':102.,'Low':99.,'Close':101.,'Volume':1000.},
                   index=pd.bdate_range(end='2026-12-22',periods=120))
    if empty:f.loc[f.index[-1],['Open','High','Low','Close']]=np.nan
    return f


class Source:
    name='offline'
    def __init__(self):self.calls=0
    def history(self,*args,**kwargs):self.calls+=1;return history(True)
    def download(self,*args,**kwargs):raise AssertionError('No short-listing chain')


@pytest.fixture
def provider(monkeypatch):
    source=Source();p=pm.MarketDataProvider(primary=source)
    monkeypatch.setattr(p,'_pace_request',lambda **kw:p.ensure_available())
    monkeypatch.setattr(cm,'completed_day',lambda *args:pd.Timestamp('2026-12-22').date())
    return p,source


def test_long_history_recovers_expected_close_and_signals_are_current(provider,monkeypatch):
    p,source=provider;calls=[]
    def raw(symbol,**kw):calls.append(kw);return history()
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',raw)
    frame=p.get_history('RDDT',period='3y',interval='1d',auto_adjust=True)
    assert source.calls==1 and len(calls)==1 and calls[0]['auto_adjust'] is True
    assert frame.attrs['chsm_tail_recovery']['status']=='recovered'
    p.get_history('RDDT',period='3y',interval='1d',auto_adjust=True)
    assert source.calls==1 and len(calls)==1
    result=dict(ticker='RDDT',df=frame,price=101.)
    context=build_support_map(result,now='2026-12-23T12:00Z')
    early=build_early_reversal(result,now='2026-12-23T12:00Z',daily_context=context)
    assert context['available'] and not context['stale']
    assert early['available'] and early['state'] not in {'stale','unavailable'}


def test_light_scan_stays_one_request_then_full_analysis_recovers_cached_tail(provider,monkeypatch):
    p,source=provider;calls=[]
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',lambda *a,**kw:calls.append(kw) or history())
    args=dict(period='3y',auto_adjust=True)
    p.get_history_light('RDDT',**args)
    assert source.calls==1 and not calls
    frame=p.get_history('RDDT',**args)
    assert source.calls==1 and len(calls)==1 and frame.Close.notna().all()


@pytest.mark.parametrize('bad',['empty','still_missing','partial','infinity','too_short','interior_hole','exception'])
def test_failed_recovery_is_bounded_and_does_not_invent_current_data(provider,monkeypatch,bad):
    p,source=provider;calls=[]
    def raw(*a,**kw):
        calls.append(kw);f=history()
        if bad=='empty':return pd.DataFrame()
        if bad=='still_missing':return f.iloc[:-1]
        if bad=='partial':f.iloc[-1,f.columns.get_loc('Low')]=np.nan
        if bad=='infinity':f.iloc[-1,f.columns.get_loc('Low')]=np.inf
        if bad=='too_short':return f.tail(1)
        if bad=='interior_hole':return f.drop(f.index[-20])
        if bad=='exception':raise RuntimeError('offline unavailable')
        return f
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',raw)
    for _ in range(3):frame=p.get_history('RDDT',interval='1d',auto_adjust=True)
    assert source.calls==1 and len(calls)==1
    assert frame.iloc[-1][['Open','High','Low','Close']].isna().all()
    assert frame.attrs['chsm_tail_recovery']['status']=='unresolved'
    assert build_support_map(dict(ticker='RDDT',df=frame),now='2026-12-23T12:00Z')['stale']


def test_rate_limit_stops_recovery_and_next_symbol(provider,monkeypatch):
    p,source=provider
    def limited(*a,**kw):raise pm.MarketDataRateLimitError('HTTP 429')
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',limited)
    with pytest.raises(pm.MarketDataRateLimitError):p.get_history('RDDT',interval='1d',auto_adjust=True)
    with pytest.raises(pm.ProviderCoolingDownError):p.get_history('ARM',interval='1d')
    assert source.calls==1


def test_good_or_running_day_does_not_trigger_extra_request(provider,monkeypatch):
    p,source=provider
    def unexpected(*a,**kw):raise AssertionError('Unnecessary recovery')
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',unexpected)
    for frame in [history(),history(True)]:
        if frame.iloc[-1].isna().any():frame.index=frame.index+pd.Timedelta(days=1)
        assert p._recover_empty_daily_tail('RDDT','RDDT',{'interval':'1d'},frame) is frame


def test_adjusted_request_never_silently_accepts_unadjusted_chart(provider,monkeypatch):
    class Response:
        status_code=200
        def raise_for_status(self):pass
        def json(self):return {'chart':{'result':[{'timestamp':[1797978600],
            'indicators':{'quote':[{'open':[100.],'high':[102.],'low':[99.],'close':[101.],'volume':[1000.]}]}}]}}
    monkeypatch.setattr(pm.requests,'get',lambda *a,**kw:Response())
    assert pm._raw_yahoo_chart_history('RDDT',auto_adjust=True).empty
    assert len(pm._raw_yahoo_chart_history('RDDT',auto_adjust=False))==1


def test_actual_chart_parser_applies_one_consistent_adjustment_to_entire_series(provider,monkeypatch):
    p,source=provider;f=history()
    class Response:
        status_code=200
        def raise_for_status(self):pass
        def json(self):return {'chart':{'result':[{'timestamp':[int(t.timestamp()) for t in f.index],
            'meta':{'currency':'USD'},'indicators':{
                'quote':[{k.lower():f[k].tolist() for k in ['Open','High','Low','Close','Volume']}],
                'adjclose':[{'adjclose':(f.Close*.5).tolist()}]}}]}}
    monkeypatch.setattr(pm.requests,'get',lambda *a,**kw:Response())
    out=p.get_history('RDDT',period='3y',interval='1d',auto_adjust=True)
    assert out.attrs['chsm_tail_recovery']['status']=='recovered'
    assert (out.Open==50.).all() and (out.High==51.).all()
    assert (out.Low==49.5).all() and (out.Close==50.5).all()


def test_unknown_adjustment_is_not_guessed(provider,monkeypatch):
    p,_=provider;calls=[]
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',lambda *a,**kw:calls.append(kw) or history())
    f=history(True)
    assert p._recover_empty_daily_tail('RDDT','RDDT',{},f) is f and not calls
