from copy import deepcopy
from pathlib import Path
import json
import pandas as pd
import pytest
from modules.pattern_relevance import assess,sort_key
from modules.radar_patterns import pattern_hits
from modules.chart_patterns import POLICY,patterns_brief


def sample(*,phase='forming',direction=1,age=2,threshold=None,price=100.,atr=2.):
    dates=pd.bdate_range(end='2026-12-04',periods=30)
    chart=[dict(index=i,date=d.date().isoformat(),open=100.,high=101.,low=99.,close=price if i==29 else 100.) for i,d in enumerate(dates)]
    threshold=100.1 if threshold is None and direction==1 else 99.9 if threshold is None else threshold
    p=dict(name='Doppelboden' if direction==1 else 'Doppeltop',kind='double_bottom' if direction==1 else 'double_top',
           direction=direction,phase=phase,reason='Gespeicherter Testbeleg',boundary_now=threshold-direction*.1,confirmation_buffer=.1,
           structure_known_at=chart[-age-1]['date'],confirmed_at=chart[-age-1]['date'] if phase=='confirmed' else None,
           projection=130. if direction==1 else 70.,projection_touched=False,break_before_known=False)
    package=dict(policy=POLICY,available=True,stale=False,chart=chart,patterns=[p],atr=atr,ticker='HALO',basis_date=chart[-1]['date'])
    return package,p


@pytest.mark.parametrize('direction',[1,-1])
def test_forming_near_threshold_is_symmetric_and_does_not_change_raw_evidence(direction):
    pkg,p=sample(direction=direction);before=deepcopy(pkg);r=assess(pkg,p)
    assert r['eligible'] and r['state']=='near' and r['distance_pct']>0 and r['distance_atr']>0
    assert pkg==before
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize('direction',[1,-1])
def test_fresh_confirmed_close_to_boundary_is_prioritized(direction):
    pkg,p=sample(direction=direction,phase='confirmed',price=101 if direction==1 else 99)
    r=assess(pkg,p)
    assert r['eligible'] and r['state']=='fresh' and r['age_bars']==2 and r['distance_pct']<0


@pytest.mark.parametrize('age,profile,eligible',[(3,'Kurzfristig',True),(4,'Kurzfristig',False),(10,'Swing',True),(11,'Swing',False)])
def test_confirmed_age_limits_are_explicit_and_do_not_reset_the_break_date(age,profile,eligible):
    pkg,p=sample(phase='confirmed',age=age,price=101);date=p['confirmed_at']
    assert assess(pkg,p,profile)['eligible'] is eligible
    assert p['confirmed_at']==date


@pytest.mark.parametrize('age,profile,eligible',[(10,'Kurzfristig',True),(11,'Kurzfristig',False),(20,'Swing',True),(21,'Swing',False)])
def test_forming_structure_age_does_not_inflate_nearby_old_bases(age,profile,eligible):
    pkg,p=sample(age=age)
    assert assess(pkg,p,profile)['eligible'] is eligible


@pytest.mark.parametrize('threshold,atr,eligible',[(102,2,True),(102.1,100,False),(101.5,1,False)])
def test_nearness_requires_both_percent_and_atr_limits(threshold,atr,eligible):
    pkg,p=sample(threshold=threshold,atr=atr)
    assert assess(pkg,p)['eligible'] is eligible


def test_swing_allows_larger_distance_but_short_term_does_not():
    pkg,p=sample(threshold=104,atr=2.1)
    assert not assess(pkg,p)['eligible'] and assess(pkg,p,'Swing')['eligible']


def test_confirmed_extension_is_not_a_fresh_trade_candidate():
    pkg,p=sample(phase='confirmed',threshold=96,price=100)
    r=assess(pkg,p)
    assert r['state']=='extended' and not r['eligible']


def test_crossed_but_volume_pending_is_not_promoted_as_near_confirmation():
    pkg,p=sample(price=101)
    assert assess(pkg,p)['state']=='pending' and not assess(pkg,p)['eligible']


def test_confirmed_pattern_back_before_buffered_line_requires_recheck():
    pkg,p=sample(phase='confirmed',price=100)
    assert assess(pkg,p)['state']=='retest' and not assess(pkg,p)['eligible']


@pytest.mark.parametrize('change',['target_touch','target_below','stale','prior_break','no_date','missing_atr','invalid_threshold'])
def test_unusable_or_unverifiable_evidence_is_not_short_term_relevant(change):
    pkg,p=sample(phase='confirmed',price=101)
    if change=='target_touch':p['projection_touched']=True
    elif change=='target_below':p['projection']=100
    elif change=='stale':pkg['stale']=True
    elif change=='prior_break':p['break_before_known']=True
    elif change=='no_date':p['confirmed_at']='2026-01-01'
    elif change=='missing_atr':pkg.pop('atr');pkg['chart']=pkg['chart'][-3:]
    else:p['boundary_now']=-10
    assert not assess(pkg,p)['eligible']


def test_legacy_package_without_atr_is_measurable_from_saved_closed_bars():
    pkg,p=sample();pkg.pop('atr')
    assert assess(pkg,p)['eligible']
    assert assess(pkg,p)['distance_atr']==pytest.approx(.05)


def test_age_counts_observed_trading_bars_not_weekend_days():
    pkg,p=sample(phase='confirmed',price=101,age=5)
    assert p['confirmed_at']=='2026-11-27'
    assert assess(pkg,p,'Swing')['age_bars']==5


def test_radar_short_term_filters_old_far_extended_and_consumed_but_all_keeps_them():
    rows=[]
    for ticker,kwargs,change in [('FRESH',dict(phase='confirmed',price=101),None),('NEAR',{},None),
        ('OLD',dict(phase='confirmed',price=101,age=8),None),('FAR',dict(threshold=110),None),
        ('LATE',dict(phase='confirmed',threshold=96),None),('DONE',dict(phase='confirmed',price=101),'consumed')]:
        pkg,p=sample(**kwargs);pkg['ticker']=ticker
        if change:p['projection_touched']=True
        rows.append(dict(ticker=ticker,chart_patterns=pkg))
    payload={'rows':rows};before=deepcopy(payload)
    hits=pattern_hits(payload,relevance='Kurzfristig')
    assert [h['ticker'] for h in hits]==['FRESH','NEAR']
    assert len(pattern_hits(payload))==6 and 'OLD' in {h['ticker'] for h in pattern_hits(payload,relevance='Swing')}
    assert payload==before


def test_short_term_brief_does_not_advertise_an_old_confirmed_pattern_as_current():
    from modules.chart_patterns import KINDS,_empty
    pkg,p=sample(phase='confirmed',price=101,age=8)
    pkg['patterns']=[p]+[_empty(kind) for kind in KINDS if kind!=p['kind']]
    text=patterns_brief(pkg)
    assert 'Kein kurzfristig' in text and 'Hintergrund' in text


def test_real_radar_ui_defaults_to_short_term_and_switches_without_loading_quotes():
    from streamlit.testing.v1 import AppTest
    pkg,p=sample(phase='confirmed',price=101,age=8)
    # Block detail cards so this UI test isolates the real radar filter and handoff.
    script=f'''import streamlit as st
from modules.radar_patterns import render_pattern_radar
payload={{'rows':[{{'ticker':'HALO','chart_patterns':{pkg!r}}}], 'processed':1,'requested':1}}
render_pattern_radar(st,payload,fresh=True,limit=0,navigate=lambda *a:None)
'''
    app=AppTest.from_string(script).run(timeout=20)
    assert not app.exception and app.selectbox(key='radar_patterns_relevance').value=='Kurzfristig'
    assert app.multiselect[0].options==[]
    app.selectbox(key='radar_patterns_relevance').set_value('Alle Belege').run()
    assert not app.exception and app.multiselect[0].options==['HALO']


def test_early_screener_projection_keeps_chart_columns_before_compact_filter():
    source=(Path(__file__).parents[1]/'legacy_app.py').read_text()
    assert '"Umfeld-Snapshot", "Kurs", "Support-Kurz", "Chartmuster-Kurz", "Fokus-Zone", "Fokus-Lesart", "Trader-Ziel"' in source


def test_old_radar_snapshot_is_background_only_even_if_its_saved_data_were_fresh():
    pkg,p=sample(phase='confirmed',price=101)
    payload={'rows':[dict(ticker='HALO',chart_patterns=pkg)]}
    assert pattern_hits(payload,relevance='Kurzfristig',fresh=True)
    assert not pattern_hits(payload,relevance='Kurzfristig',fresh=False)
    background=pattern_hits(payload,relevance='Alle Belege',fresh=False)
    assert len(background)==1 and background[0]['relevance']['state']=='stale'
