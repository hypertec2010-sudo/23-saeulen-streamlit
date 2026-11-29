from copy import deepcopy
from pathlib import Path
import json
import pandas as pd
import pytest
from modules import chart_markets as cm
from modules.chart_patterns import build_chart_patterns,KINDS
from modules.support_map import build_support_map
from modules.focus_zones import build_focus_zones
from modules.trade_watch import market_for as watcher_market_for
from modules.radar_patterns import scan_patterns,pattern_hits
from test_chart_patterns_cm import fixture

NOW='2026-11-29T10:00Z'
SUFFIXES=list(cm.MARKETS)


def foreign(kind,suffix,phase='confirmed'):
    r=fixture(kind,phase)
    code=cm.MARKETS[suffix][0];cal=cm.calendar(code,2026)
    sessions=cal.sessions[cal.sessions<='2026-11-27'][-len(r['df']):]
    r['df'].index=pd.DatetimeIndex(sessions).tz_localize(None)
    r['ticker']='0700.HK' if suffix=='HK' else '7203.T' if suffix=='T' else 'TEST.'+suffix
    return r


@pytest.mark.parametrize('suffix',SUFFIXES)
@pytest.mark.parametrize('kind',list(KINDS))
def test_all_six_formations_work_on_each_additional_exchange(suffix,kind):
    r=foreign(kind,suffix);before=r['df'].copy(deep=True)
    p=build_chart_patterns(r,now=NOW)
    assert p['available'] and not p['stale'],p
    match=next(item for item in p['patterns'] if item['kind']==kind)
    assert match['phase']=='confirmed',match
    assert p['market']==cm.MARKETS[suffix][0] and p['timezone']==cm.MARKETS[suffix][2]
    assert p['calendar_version']=='exchange_calendars '+cm.CALENDAR_VERSION
    assert p['basis_date']=='2026-11-27'
    assert match['confirmed_at']>=match['structure_known_at']
    pd.testing.assert_frame_equal(before,r['df']);json.dumps(p,allow_nan=False)


@pytest.mark.parametrize('suffix',SUFFIXES)
def test_before_close_and_finality_buffer_no_running_bar_can_confirm(suffix):
    r=foreign('double_bottom',suffix,phase='forming')
    cal=cm.calendar(cm.MARKETS[suffix][0],2026)
    close=cal.session_close('2026-11-27')
    cutoff=close+pd.Timedelta(minutes=30)
    before=build_chart_patterns(r,now=cutoff-pd.Timedelta(seconds=1))
    r['df'].iloc[-1,r['df'].columns.get_loc('Close')]=160
    r['df'].iloc[-1,r['df'].columns.get_loc('High')]=170
    assert build_chart_patterns(r,now=cutoff-pd.Timedelta(seconds=1))==before
    assert cm.completed_day(cutoff,cm.MARKETS[suffix][0]).isoformat()=='2026-11-27'


@pytest.mark.parametrize('suffix',['L','SW','PA','AS','TO','T','HK','AX','NZ','SS'])
def test_closed_holiday_is_not_a_completed_trading_day(suffix):
    code=cm.MARKETS[suffix][0];cal=cm.calendar(code,2026)
    # Pick a weekday holiday from the actual pinned calendar in the year.
    valid={d.date() for d in cal.sessions}
    holiday=next(d.date() for d in pd.bdate_range('2026-01-01','2026-11-27') if d.date() not in valid)
    now=pd.Timestamp(str(holiday)+' 23:59',tz=cm.MARKETS[suffix][2])
    expected=max(d for d in valid if d<holiday)
    assert cm.completed_day(now,code)==expected


@pytest.mark.parametrize('suffix',['L','TO','AX','T','HK'])
def test_dst_and_early_close_use_calendar_instants(suffix):
    code=cm.MARKETS[suffix][0];cal=cm.calendar(code,2026)
    for label in ['2026-03-09','2026-03-30','2026-10-26','2026-11-02','2026-12-24']:
        if not cal.is_session(label):continue
        close=cal.session_close(label)
        assert cm.completed_day(close+pd.Timedelta(minutes=29),code)<pd.Timestamp(label).date()
        assert cm.completed_day(close+pd.Timedelta(minutes=30),code)==pd.Timestamp(label).date()


def test_timezone_conversion_keeps_asian_next_day_labels_and_does_not_mutate_source():
    r=foreign('double_bottom','NZ');source=r['df'].copy(deep=True)
    r['df'].index=r['df'].index.tz_localize('Pacific/Auckland').tz_convert('UTC')
    before=r['df'].copy(deep=True)
    p=build_chart_patterns(r,now=NOW)
    assert p['available'] and p['basis_date']=='2026-11-27'
    pd.testing.assert_frame_equal(before,r['df'])
    normalized=cm.daily_frame(r['df'],'XNZE')
    pd.testing.assert_frame_equal(normalized,source,check_freq=False)


def test_legitimate_long_holiday_gap_is_not_a_missing_data_error():
    r=foreign('double_bottom','SS');cal=cm.calendar('XSHG',2026)
    sessions=cal.sessions[(cal.sessions>='2026-01-01') & (cal.sessions<='2026-11-27')]
    f=pd.DataFrame(dict(Open=100.,High=101.,Low=99.,Close=100.,Volume=1e6),index=sessions)
    r['df']=f
    assert build_support_map(r,now=NOW)['available']
    r['df']=f.drop(f.index[20:30])
    assert not build_support_map(r,now=NOW)['available']


def test_holiday_candle_and_unknown_market_are_explicitly_blocked():
    r=foreign('double_bottom','L')
    added=r['df'].iloc[[-1]].copy();added.index=pd.to_datetime(['2026-08-31'])
    r['df']=pd.concat([r['df'],added]).sort_index()
    assert not build_chart_patterns(r,now=NOW)['available']
    for symbol in ['TEST.UNKNOWN','TEST.NS','TEST.SZ','BTC-USD','^N225']:
        with pytest.raises(ValueError):cm.market_for(symbol)
    assert cm.market_for(' BRK.B ')=='US'
    assert cm.market_for('SAP.DE')=='XETRA'
    with pytest.raises(ValueError):watcher_market_for('SHEL.L')


def test_missing_dependency_or_unpublished_calendar_has_no_weekday_fallback(monkeypatch):
    import sys
    cm.calendar.cache_clear()
    monkeypatch.setitem(sys.modules,'exchange_calendars',None)
    with pytest.raises(ValueError,match='fehlt exchange-calendars'):cm.completed_day(pd.Timestamp(NOW),'XLON')
    cm.calendar.cache_clear()


def test_foreign_focus_zones_reuse_the_same_calendar_without_currency_guess():
    r=foreign('double_bottom','HK');r.pop('ccy',None)
    support=build_support_map(r,now=NOW);focus=build_focus_zones(r,now=NOW)
    assert support['available'] and focus['available']
    assert support['basis_date']==focus['basis_date']=='2026-11-27'
    assert focus['currency']==''


def test_radar_runs_one_existing_daily_request_per_foreign_symbol():
    symbols=['TEST.L','TEST.SW','0700.HK'];frames={s:foreign('double_bottom',s.rsplit('.',1)[1])['df'] for s in symbols}
    calls=[]
    def load(symbol):calls.append(symbol);return frames[symbol]
    p=scan_patterns(symbols=symbols,resolution=[],universe='Eigene Liste',entries=symbols,model_version='v30.21cz',
        source='manual',start=pd.Timestamp(NOW).to_pydatetime(),history_loader=load,clock=lambda:pd.Timestamp(NOW).to_pydatetime())
    assert calls==symbols and not p['errors'] and p['full_analysis_count']==0
    assert {h['ticker'] for h in pattern_hits(p)}==set(symbols)


def test_suffix_and_calendar_catalog_are_in_ui_and_pinned_requirements():
    root=Path(__file__).parents[1]
    assert 'exchange-calendars==4.13.3' in (root/'requirements.txt').read_text()
    assert 'catalog_rows()' in (root/'modules/candidate_radar_ui.py').read_text()
    assert len(cm.catalog_rows())==27


def test_calendar_horizon_failure_is_reported_and_does_not_affect_us(monkeypatch):
    import exchange_calendars as xcals
    cm.calendar.cache_clear()
    monkeypatch.setattr(xcals,'get_calendar',lambda *args,**kwargs:(_ for _ in ()).throw(ValueError('holidays unknown')))
    with pytest.raises(ValueError,match='nicht verfügbar'):cm.completed_day(pd.Timestamp(NOW),'XSHG')
    assert cm.completed_day(pd.Timestamp(NOW),'US').isoformat()=='2026-11-27'
    cm.calendar.cache_clear()


def test_timezone_after_midnight_does_not_accept_asian_running_monday():
    r=foreign('double_bottom','T',phase='forming')
    extra=r['df'].iloc[[-1]].copy();extra.index=pd.to_datetime(['2026-11-30'])
    now='2026-11-29T16:00Z'  # Already Monday 01:00 in Tokyo, still Sunday UTC.
    before=build_chart_patterns(r,now=now)
    r['df']=pd.concat([r['df'],extra])
    assert build_chart_patterns(r,now=now)==before


def test_trade_watcher_rejection_does_not_claim_daily_patterns_are_unsupported():
    from modules.watch_setups import detect
    r=foreign('double_bottom','L')
    report=detect(r,now=NOW)
    assert not report['eligible'] and report['reason_code']=='unreadable'
    assert 'Trade-Wächter' in report['reason'] and 'Tagesmuster-Erkennung unterstützt weitere' in report['reason']
    assert build_chart_patterns(r,now=NOW)['available']
