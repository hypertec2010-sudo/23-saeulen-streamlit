from datetime import date
import pandas as pd
import pytest
from modules import chart_markets as cm, market_calendar as mc, opportunities as op
from modules.radar_calendar import dates_by_market
from modules.chart_patterns import build_chart_patterns
from modules.radar_opportunities import LightScan

NOW=pd.Timestamp('2027-01-01T22:00Z')


@pytest.mark.parametrize('market',list(cm.LEGACY)+[spec[0] for spec in cm.MARKETS.values()])
def test_rollover(market):
    for now in [NOW,pd.Timestamp('2027-12-30T12:00Z')]:
        d=cm.completed_day(now,market)
        assert 0<=(now.date()-d).days<10
        assert mc.bounds(d,market)[1]+pd.Timedelta(minutes=30)<=now
    assert not mc.notice(market,date(2027,1,1))


@pytest.mark.parametrize('suffix,day,sessions', [('SI','2026-12-31',253),('SS','2026-12-31',243),('BO','2027-01-01',252)])
def test_scores_and_expiration(suffix,day,sessions):
    ticker='TEST.'+suffix
    market=cm.market_for(ticker)
    cal=cm.calendar(market,2027)
    assert len(cal.schedule.loc['2027'])==sessions
    idx=cal.sessions[cal.sessions<=day][-650:]
    assert len(idx)==650
    c=pd.Series(range(100,750),index=idx,dtype=float)
    f=pd.DataFrame(dict(Open=c,High=c+1,Low=c-1,Close=c,Volume=100.))
    f.attrs['chsm_history']=dict(fetched_at='2027-01-01T20:00Z')
    light={'ticker':ticker,'light_score':55}
    scan=LightScan(None,(),None)
    scan.add(light,f,'Ausgewogen',NOW)
    assert light['chart_patterns']['available'],light['signal_notes']
    scan.rank([light],'Klassisch',NOW)
    assert light['trading']['day']==day
    assert mc.notice(market,date(2027,10,5))
    with pytest.raises(ValueError,match='Kalenderupdate'):
        cm.completed_day(pd.Timestamp('2028-01-02T00:00Z'),market)


def test_holidays_and_special_days():
    assert not mc.bounds(date(2027,3,10),'XSES')
    for day in ['2027-02-05','2027-12-24','2027-12-31']:
        assert mc.bounds(date.fromisoformat(day),'XSES')[1].hour==4
    assert not mc.bounds(date(2027,1,26),'XBOM')
    assert mc.bounds(date(2026,11,8),'XBOM')
    assert cm.completed_day(pd.Timestamp('2027-10-30 00:29',tz='Asia/Kolkata'),'XBOM')==date(2027,10,28)
    assert cm.completed_day(pd.Timestamp('2027-10-30 00:30',tz='Asia/Kolkata'),'XBOM')==mc.MUHURAT
    assert not op._session_gap(date(2027,2,4),date(2027,2,15),'XSHG')
    assert op._session_gap(date(2027,2,4),date(2027,2,16),'XSHG')
    assert mc.bounds(date(2029,12,24),'US')[1].hour==18
    assert not mc.bounds(date(2028,7,4),'US')
    assert mc.bounds(date(2028,7,3),'US')[1].hour==17


def test_market_counts():
    p={'preselection':[dict(ticker=t,chart_patterns=dict(basis_date=d)) for t,d in
        [('AAPL','2026-12-31'),('SAP.DE','2026-12-30'),('BAS.DE','2026-12-29'),('B.BO','2027-01-01')]],
        'light_errors':[dict(ticker='BAD.DE')]}
    rows=list(dates_by_market(p,NOW))
    assert [r['expected'] for r in rows]==['2026-12-31','2026-12-30','2027-01-01']
    assert rows[1]['total']==3 and len(rows[1]['mismatches'])==2


def test_ui_displays_dates_and_warning_without_network():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
import pandas as pd
from modules.radar_calendar import render_notices,render_dates
now=pd.Timestamp('2027-12-24T11:00Z')
render_notices(st,['D05.SI','SAP.DE'],now)
render_dates(st,{'provider_strategy':'whole-universe-patterns','rows':[
    {'ticker':'D05.SI','chart_patterns':{'basis_date':'2027-12-23'}},
    {'ticker':'SAP.DE','chart_patterns':{'basis_date':'2027-12-23'}}]},now)
""").run(timeout=20)
    assert not app.exception
    assert any('XSES' in w.value and '2028' in w.value for w in app.warning)
    assert any('2027-12-24' in c.value and '2027-12-23' in c.value for c in app.caption)
    assert any('Xetra' in c.value and '1/1' in c.value for c in app.caption)
