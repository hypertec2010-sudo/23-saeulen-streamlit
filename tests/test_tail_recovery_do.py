"""v30.21dp regression: automatic v30.21do tail recovery is withdrawn."""
import numpy as np
import pandas as pd
import pytest
from modules import provider_manager as pm
from modules.support_map import build_support_map


class Source:
    name='offline'
    def __init__(self):self.calls=0;self.limited=False
    def history(self,*args,**kwargs):
        self.calls+=1
        if self.limited:raise pm.MarketDataRateLimitError('HTTP 429')
        f=pd.DataFrame({'Open':100.,'High':102.,'Low':99.,'Close':101.,'Volume':1000.},
                       index=pd.bdate_range(end='2026-12-22',periods=120))
        f.loc[f.index[-1],['Open','High','Low','Close']]=np.nan
        return f
    def download(self,*args,**kwargs):raise AssertionError('No additional download expected')


@pytest.fixture
def provider(monkeypatch):
    source=Source();p=pm.MarketDataProvider(primary=source);calls=[]
    monkeypatch.setattr(p,'_pace_request',lambda **kw:p.ensure_available())
    def raw(*a,**kw):calls.append(kw);raise AssertionError('No automatic tail recovery')
    monkeypatch.setattr(pm,'_raw_yahoo_chart_history',raw)
    return p,source,calls


def test_missing_completed_day_does_not_add_requests_or_fabricate_freshness(provider):
    p,source,calls=provider
    for _ in range(3):frame=p.get_history('RDDT',period='3y',interval='1d',auto_adjust=True)
    assert source.calls==1 and not calls
    context=build_support_map({'ticker':'RDDT','df':frame},now='2026-12-23T12:00Z')
    assert context['available'] and context['stale'] and context['basis_date']=='2026-12-21'


def test_light_and_full_share_cache_without_extra_recovery(provider):
    p,source,calls=provider;kw=dict(period='3y',auto_adjust=True)
    p.get_history_light('RDDT',**kw);p.get_history('RDDT',**kw)
    assert source.calls==1 and not calls


def test_deliberate_manual_refresh_is_one_normal_request_not_extra_retry_chain(provider):
    p,source,calls=provider
    p.get_history('RDDT',period='3y',auto_adjust=True)
    with pm.history_refresh_scope('selective-v3021d-one'):
        for _ in range(3):p.get_history('RDDT',period='3y',auto_adjust=True)
    assert source.calls==2 and not calls


def test_429_blocks_following_symbol_and_manual_refresh_does_not_bypass(provider):
    p,source,calls=provider;source.limited=True
    with pytest.raises(pm.MarketDataRateLimitError):p.get_history('RDDT',auto_adjust=True)
    with pm.history_refresh_scope('selective-v3021d-one'),pytest.raises(pm.ProviderCoolingDownError):
        p.get_history('ARM',auto_adjust=True)
    assert source.calls==1 and not calls
