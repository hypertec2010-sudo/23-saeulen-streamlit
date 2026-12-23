from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from modules import pie_planner as pp
from modules import pie_regime as dev
from modules.early_reversal import POLICY as EARLY_POLICY
from test_pie_planner_dc import scan,holdings,loose,history,NOW,DATE


def curve(ticker='HALO',kind='stable',lamp='⚪'):
    r=scan(ticker,state='hold',lamp=lamp)
    if kind=='stable':c=np.r_[np.linspace(160,110,70),np.linspace(110,90,10),np.linspace(90,100,10)]
    elif kind=='flat':c=np.r_[np.linspace(140,90,80),[90.]*10]
    elif kind=='worse':c=np.r_[np.linspace(140,100,72),np.linspace(100,85,7),[86,87,88,90,91,90,89,88,87,86,85.8]]
    elif kind=='broken':c=np.r_[np.linspace(140,90,89),80.]
    elif kind=='extended':c=np.r_[np.linspace(140,90,84),[92,95,100,105,110,120]]
    elif kind=='strong':c=np.linspace(80,120,90)
    else:raise ValueError(kind)
    dates=pd.bdate_range(end=DATE,periods=len(c))
    r['__chart_patterns']['chart']=[dict(date=d.date().isoformat(),close=float(x),high=float(x)+1,low=float(x)-1) for d,x in zip(dates,c)]
    r['__risk_basis']['price']=float(c[-1]);r['__early_reversal']={}
    r['Ampel']=lamp
    return r


def hint(row,state='early',families=('Kurs','Momentum','Volumen')):
    price=row['__chart_patterns']['chart'][-1]['close']
    row['__early_reversal']=dict(policy=EARLY_POLICY,ticker=row['Ticker'],available=True,basis_date=DATE,market='US',
        state=state,families=list(families),evidence=[dict(family=f,date=DATE) for f in families],
        confirmation=price-.2,invalidation=price-4,metrics=dict(price=price,price_break=True,recent_decline=True))
    return row


def hist_for(rows):
    return {r['Ticker']:{'2026-12-11':dict(state=pp.signal(r,now=NOW)['state'],
        regime=pp.signal(r,now=NOW)['regime'],signal_policy=pp.SIGNAL_POLICY)} for r in rows}


@pytest.mark.parametrize('kind,regime,state',[('stable','stabilizing','hold'),('flat','weak','hold'),
    ('worse','deteriorating','reduce'),('broken','broken','reduce'),('extended','extended','hold'),('strong','strong','increase')])
def test_distinct_development_states_from_same_white_entry_lamp(kind,regime,state):
    result=pp.signal(curve(kind=kind),now=NOW)
    assert result['regime']==regime and result['state']==state


@pytest.mark.parametrize('lamp',['🔴','⚪','🟡','🟢'])
def test_lamp_color_neither_causes_reduction_nor_changes_price_development(lamp):
    result=pp.signal(curve(lamp=lamp),now=NOW)
    assert result['state']=='hold' and result['regime']=='stabilizing'


def test_old_minus_five_percent_and_falling_ma50_alone_do_not_reduce_anymore():
    r=curve();s=pp.signal(r,now=NOW)
    assert s['price']<s['ma50'] and s['ret20']< -5 and s['ret5']>0
    plan=pp.plan(holdings(('HALO',),(400.,),('Tech',)),[r],cash=600,rules=loose(),history=hist_for([r]),now=NOW)
    assert plan['rows'][0]['Änderung pp']==0
    assert plan['rows'][0]['Nächster Schritt']=='Gewicht beibehalten'


def test_fresh_break_takes_priority_over_a_bullish_early_hint():
    result=pp.signal(hint(curve(kind='broken')),now=NOW)
    assert result['regime']=='broken' and result['state']=='reduce'


def test_fresh_multifamily_recovery_is_visible_despite_white_lamp():
    result=pp.signal(hint(curve()),now=NOW)
    assert result['regime']=='recovery' and result['state']=='increase'
    assert len(result['hint_families'])==3


@pytest.mark.parametrize('bad',['policy','date','price','market','ticker','families','evidence','boundary','invalidation','break'])
def test_unverified_or_mismatched_hint_never_creates_recovery_candidate(bad):
    r=hint(curve());e=r['__early_reversal']
    if bad=='policy':e['policy']='old'
    elif bad=='date':e['basis_date']='2026-12-11'
    elif bad=='price':e['metrics']['price']=999.
    elif bad=='market':e['market']='XETRA'
    elif bad=='ticker':e['ticker']='OTHER'
    elif bad=='families':e['families']=['Kurs','Momentum','Momentum']
    elif bad=='evidence':e['evidence']=[]
    elif bad=='boundary':e['confirmation']=999.
    elif bad=='invalidation':e['invalidation']=999.
    elif bad=='break':e['metrics']['price_break']=False
    result=pp.signal(r,now=NOW)
    assert result['regime']!='recovery' and result['state']=='hold'


def test_peer_comparison_uses_complete_common_window_and_does_not_promote_weakest_loser():
    rows=[curve('A','worse'),curve('B','flat'),curve('C','stable')]
    signals=dev.peers({r['Ticker']:pp.signal(r,now=NOW) for r in rows})
    assert all(s['peer_count']==3 for s in signals.values())
    assert signals['C']['rank']==100. and signals['C']['state']=='hold'
    assert signals['A']['state']=='reduce'
    common={s['peer_window'] for s in signals.values()}
    assert len(common)==1


def test_peer_rank_ties_and_native_unit_rescaling_do_not_create_false_leaders():
    rows=[curve(t,'strong') for t in ['A','B','C']]
    for i,r in enumerate(rows):
        for b in r['__chart_patterns']['chart']:b['close']*=100**i
    signals=dev.peers({r['Ticker']:pp.signal(r,now=NOW) for r in rows})
    assert all(s['rank']==50. and s['peer_advantage']==0 for s in signals.values())


def test_incomplete_or_small_peer_cohort_does_not_silently_exclude_members():
    a=pp.signal(curve(),now=NOW);b=pp.signal(curve('OTHER'),now=NOW)
    assert dev.peers({'A':a,'B':b})['A']['rank'] is None
    missing=pp.signal({'Ticker':'MISSING'},now=NOW)
    result=dev.peers({'A':a,'B':b,'MISSING':missing})
    assert all(s['rank'] is None for s in result.values())
    assert 'unvollständig' in result['A']['peer_note']


def test_different_market_basis_days_use_same_comparison_end_not_later_local_candle():
    a=pp.signal(curve(),now=NOW);b=deepcopy(a);c=deepcopy(a)
    c['basis_date']='2026-12-15';c['_closes']['2026-12-15']=1000000.
    signals=dev.peers({'A':a,'B':b,'C':c})
    assert all(s['rank']==50. for s in signals.values())
    assert signals['C']['peer_window'].endswith(DATE)


def recovery_cohort():
    return [hint(curve('A','stable')),curve('B','worse'),curve('C','flat')]


def test_recovery_addition_is_limited_and_requires_relative_leadership_and_rr():
    rows=recovery_cohort();before=deepcopy(rows)
    h=holdings(('A','B','C'),(100.,300.,300.),('Tech','Health','Other'))
    p=pp.plan(h,rows,cash=300,history=hist_for(rows),rules=loose(),now=NOW)
    a=next(r for r in p['rows'] if r['Ticker']=='A')
    assert a['Änderung pp']==pytest.approx(1.) and a['Nächster Schritt']=='Begrenzte Wiederaufstockung'
    assert a['Pie-Rang %']==100 and a['Entwicklung']=='Frühe Erholung bestätigt'
    assert rows==before
    rows[0]['__risk_basis']['crv']=.5
    p=pp.plan(h,rows,cash=300,history=hist_for(rows),rules=loose(),now=NOW)
    assert next(r for r in p['rows'] if r['Ticker']=='A')['Änderung pp']==0


def test_recovery_above_small_restore_target_is_not_reduced_and_weak_names_not_bought():
    rows=recovery_cohort()
    p=pp.plan(holdings(('A','B','C'),(400.,100.,100.),('X','Y','Z')),rows,cash=400,
              history=hist_for(rows),rules=loose(),now=NOW)
    a=next(r for r in p['rows'] if r['Ticker']=='A')
    assert a['Änderung pp']==0 and a['Regelziel %']>=a['Ist %']
    assert all(r['Änderung pp']<=0 for r in p['rows'] if r['Ticker']!='A')


def test_legacy_confirmations_do_not_carry_over_after_new_rules():
    r=curve(kind='broken');h={'HALO':{'2026-12-11':{'state':'reduce'}}}
    p=pp.plan(holdings(('HALO',),(400.,),('Tech',)),[r],cash=600,history=h,rules=loose(),now=NOW)
    assert p['rows'][0]['Bestätigte Stände']==1 and p['rows'][0]['Änderung pp']==0
    assert any('frühere Bestätigungen' in w for w in p['warnings'])
    assert p['history']['HALO']['2026-12-11']==h['HALO']['2026-12-11']
    assert p['history']['HALO'][DATE]['signal_policy']==pp.SIGNAL_POLICY


def test_risk_cap_reductions_remain_explicit_even_when_stabilizing():
    r=curve();p=pp.plan(holdings(('HALO',),(900.,),('Tech',)),[r],cash=100,now=NOW)
    assert p['rows'][0]['Entwicklung']=='Schwach · zunehmend stabil'
    assert p['rows'][0]['Änderung pp']<0 and p['rows'][0]['Änderungsgrund']=='Risikogrenze'


def test_same_day_repeated_save_counts_once_and_regime_change_resets_confirmation():
    r=curve(kind='strong');signals={'HALO':pp.signal(r,now=NOW)};h={}
    for _ in range(10):h=pp.observations(h,signals,now=NOW)
    assert len(h['HALO'])==1
    assert pp.persistence(h,'HALO',DATE,'increase',2,'strong')==1
    h['HALO']['2026-12-11']={'state':'increase','regime':'recovery','signal_policy':pp.SIGNAL_POLICY}
    assert pp.persistence(h,'HALO',DATE,'increase',2,'strong')==1


def test_all_weak_or_flat_names_never_become_buy_candidates_by_ranking():
    rows=[curve(t,'flat') for t in ['A','B','C']]
    p=pp.plan(holdings(('A','B','C'),(100.,100.,100.),('X','Y','Z')),rows,cash=700,
              rules=loose(),history=hist_for(rows),now=NOW)
    assert all(r['Änderung pp']==0 for r in p['rows'])
    assert p['cash_next_pct']==70.


def test_no_new_market_data_calls_or_score_mutations_in_development_module():
    source=Path(dev.__file__).read_text()
    assert 'yfinance' not in source and 'requests' not in source and 'provider_manager' not in source
    r=hint(curve());before=deepcopy(r)
    pp.signal(r,now=NOW)
    assert r==before


def test_fresh_bearish_structure_overrides_recovery_hint(monkeypatch):
    r=hint(curve());r['__chart_patterns']['patterns']=[{'direction':-1,'phase':'confirmed'}]
    monkeypatch.setattr(dev,'assess',lambda *a,**k:{'eligible':True})
    assert pp.signal(r,now=NOW)['regime']=='broken'


@pytest.mark.parametrize('bad',['earnings','ineligible_rr','wrong_risk_date','extended','missing_peer'])
def test_recovery_promotion_respects_risk_and_data_gates(bad):
    rows=recovery_cohort()
    if bad=='earnings':rows[0]['__diag_setup_earnings_block']=True
    elif bad=='ineligible_rr':rows[0]['__risk_basis']['crv_eligible']=False
    elif bad=='wrong_risk_date':rows[0]['__risk_basis']['data_date']='2026-12-11'
    elif bad=='extended':rows[0]['__early_reversal']['state']='extended'
    elif bad=='missing_peer':rows.pop()
    p=pp.plan(holdings(('A','B','C'),(100.,300.,300.),('X','Y','Z')),rows,cash=300,
              history=hist_for(rows),rules=loose(),now=NOW)
    assert next(r for r in p['rows'] if r['Ticker']=='A')['Änderung pp']==0


def test_actual_ui_displays_development_action_and_persists_new_policy_review(monkeypatch):
    from streamlit.testing.v1 import AppTest
    # The app script uses the current completed day, synthetic curves and no HTTP.
    script='''import streamlit as st
import pandas as pd
from copy import deepcopy
from hashlib import sha256
from modules.pie_planner_ui import render
from modules.pie_planner import DEFAULTS,SIGNAL_POLICY
from modules.chart_markets import completed_day
from modules.pie_valuation import build_quote
from test_pie_development_dj import recovery_cohort
now=pd.Timestamp.now(tz='UTC');day=completed_day(now,'US').isoformat()
rows=recovery_cohort();past=(pd.Timestamp(day)-pd.offsets.BDay(1)).date().isoformat()
hist={};positions=[]
for row,amount,regime,state in zip(rows,[100.,300.,300.],['recovery','deteriorating','weak'],['increase','reduce','hold']):
    p=row['__chart_patterns'];dates=pd.bdate_range(end=day,periods=len(p['chart']))
    for b,d in zip(p['chart'],dates):b['date']=d.date().isoformat()
    p['basis_date']=day
    row['__risk_basis']['data_date']=day
    if row.get('__early_reversal'):
        row['__early_reversal']['basis_date']=day
        for evidence in row['__early_reversal']['evidence']:evidence['date']=day
    q=build_quote(dict(ticker=row['Ticker'],info={'currency':'EUR'},history_metadata={'fetched_at':now.isoformat()}),p)
    row['__pie_quote']=q
    positions.append(dict(Ticker=row['Ticker'],Gruppe=row['Ticker'],Stückzahl=amount/p['chart'][-1]['close']))
    hist[row['Ticker']]={past:dict(state=state,regime=regime,signal_policy=SIGNAL_POLICY)}
key='pie_dc_'+sha256(b'owner|Mein Pie').hexdigest()[:16]
st.session_state.setdefault(key,{'owner':'owner','history':hist,'reviews':[],
 'config':{'holdings':positions,'cash':300.,'currency':'EUR','rules':{**DEFAULTS,'max_stock':100.,'max_group':100.,'turnover':200.}}})
class Storage:
    user_id='owner'
    def load_namespace(self,*a,**k):return st.session_state.get('saved')
    def save_namespace(self,ns,data):st.session_state.saved=deepcopy(data);return True
render(st,pd.DataFrame(rows),storage=Storage(),watchlist='Example')
'''
    app=AppTest.from_string(script).run(timeout=20);app.toggle[0].set_value(True).run()
    assert not app.exception
    table=next(df.value for df in app.dataframe if 'Entwicklung' in df.value)
    assert table.loc[table['Ticker']=='A','Nächster Schritt'].iloc[0]=='Begrenzte Wiederaufstockung'
    assert 'Signal' not in table and 'Bestätigung' in table
    assert 'Was fehlt zur Änderung?' in table and 'Relative Kursstärke im Pie (0–100)' in table
    assert 'Pie-Rang %' not in table
    assert (table['Prüfstand']=='Aktueller Tagesstand noch nicht gespeichert').all()
    next(t for t in app.toggle if t.label=='Ausführliche Prüftabelle anzeigen').set_value(True).run()
    assert not app.exception and sum('Entwicklung' in df.value for df in app.dataframe)==2
    next(b for b in app.button if b.label=='Pie und diesen Prüfstand speichern').click().run()
    assert not app.exception
    saved=app.session_state['saved']
    table=next(df.value for df in app.dataframe if 'Entwicklung' in df.value)
    assert (table['Prüfstand']=='Tagesstand gespeichert').all()
    assert saved['reviews'][-1]['signal_policy']==pp.SIGNAL_POLICY
    assert saved['reviews'][-1]['development']['A']['regime']=='recovery'
