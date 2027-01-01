from datetime import date
import pandas as pd
import pytest
from modules import chart_markets as cm, opportunities as op, candidate_radar as radar
from modules.trade_watch import session_bounds
from modules.radar_review import overview
from test_radar_opportunities_dr import store

NOW = pd.Timestamp('2027-01-01T19:00Z')


@pytest.mark.parametrize('day,expected',[
    ('2026-12-24 19:00','2026-12-23'),('2026-12-30 14:29','2026-12-29'),
    ('2026-12-30 14:30','2026-12-30'),('2026-12-31 18:25','2026-12-30'),
    ('2027-01-01 19:00','2026-12-30'),('2027-01-03 20:00','2026-12-30'),
    ('2027-01-04 17:59','2026-12-30'),('2027-01-04 18:00','2027-01-04'),
    ('2027-03-29 20:00','2027-03-25'),('2027-03-30 18:00','2027-03-30')])
def test_last_close(day,expected):
    assert cm.completed_day(pd.Timestamp(day,tz='Europe/Berlin'),'XETRA').isoformat()==expected


def test_follow():
    assert session_bounds(date(2026,12,31),'XETRA') is None
    assert session_bounds(date(2027,1,1),'XETRA') is None
    assert not op._session_gap(date(2026,12,30),date(2027,1,4),'XETRA')
    assert op._session_gap(date(2026,12,29),date(2027,1,4),'XETRA')
    assert session_bounds(date(2026,12,31),'US') is not None


def test_radar_new_year(store):
    loaded=[]
    frames={}
    def load(t):
        loaded.append(t)
        end='2026-12-29' if t=='BMW.DE' else '2026-12-30'
        idx=cm.calendar('XETR',2026).schedule.loc[:end].index[-110:]
        c=pd.Series(range(100,210),index=idx,dtype=float)
        df=pd.DataFrame(dict(Open=c,High=c+1,Low=c-1,Close=c,Volume=100.))
        df.attrs['chsm_history']=dict(fetched_at='2027-01-01T09:00Z')
        frames[t]=df
        return df
    def analyze(ticker,**kw):
        return dict(ticker=ticker,df=frames[ticker],price=209.,confidence_info={'coverage':1.})
    entries=['ADS.DE','SAP.DE','BMW.DE']
    p=radar.run_two_stage_scan(universe='Eigene Liste',style='Ausgewogen',entries=entries,
        history_loader=load, storage=store,clock=lambda:NOW,analyze=analyze,
        decide=lambda *_:dict(grade='A',score=80,bucket='Jetzt prüfbar'),
        entry_package=lambda *_:dict(price=209.,stop=206.,tp1=215.,crv=2.,entry_zone='208–209',entry_distance_pct=0.))
    assert loaded==entries and set(p['preselected_symbols'])==set(entries[:2])
    for r in p['preselection']:
        if r['ticker']=='BMW.DE':
            assert not r.get('trading') and r['chart_patterns']['stale']
        else:
            assert r['trading']['day']=='2026-12-30'
            assert r['trading']['Kurzfrist']>=0 and r['trading']['Swing']>=0
            assert not r['chart_patterns']['stale']
    summary,_=overview(p,p['rows'],NOW,True)
    assert summary['Swing']['count']==summary['Kurzfrist']['count']==2
