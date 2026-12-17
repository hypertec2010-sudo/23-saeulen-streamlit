from copy import deepcopy
from types import SimpleNamespace
import json
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
from modules import pie_planner as pp
from modules.pie_research import compare

NOW='2026-12-14T23:00Z'
DATE='2026-12-14'


def scan(ticker='HALO',state='increase',lamp='🟢',crv=2.):
    dates=pd.bdate_range(end=DATE,periods=90)
    close=np.linspace(80,120,90)
    if state=='reduce':close[-1]=90.
    if state=='hold':lamp='🔴'
    p=dict(policy='chart_patterns_v30.21cm',ticker=ticker,available=True,stale=False,basis_date=DATE,atr=2.,
           chart=[dict(date=d.date().isoformat(),close=float(c),high=float(c)+1,low=float(c)-1) for d,c in zip(dates,close)],patterns=[])
    return dict(Ticker=ticker,Ampel=lamp,__chart_patterns=p,__risk_basis={'crv':crv,'crv_eligible':True,'version':'v30.21bv','ticker':ticker,'price':float(close[-1]),'fingerprint':'test-basis','data_date':DATE},
                __early_reversal={'state':'early','basis_date':DATE})


def history(symbols,state='increase',date='2026-12-11'):
    return {s:{date:dict(state=state,reason='test',signal_policy=pp.SIGNAL_POLICY,regime='strong' if state=='increase' else 'broken' if state=='reduce' else 'neutral')} for s in symbols}


def holdings(symbols=('HALO','OTHER'),values=(400.,400.),groups=('Tech','Health')):
    return pd.DataFrame([dict(Ticker=s,Istwert=v,Gruppe=g) for s,v,g in zip(symbols,values,groups)])


def loose(**overrides):return dict(max_stock=100.,max_group=100.,max_equity=90.,turnover=200.,**overrides)


def test_red_entry_lamp_does_not_override_strong_price_development_or_skip_confirmation():
    s=pp.signal(scan(state='hold'),now=NOW)
    assert s['state']=='increase' and s['regime']=='strong'
    p=pp.plan(holdings(),pd.DataFrame([scan(state='hold'),scan('OTHER',state='hold')]),cash=200,rules=loose(),now=NOW)
    assert all(r['Änderung pp']==0 for r in p['rows'])


def test_confirmed_price_trend_with_risk_basis_can_increase():
    frame=pd.DataFrame([scan(),scan('OTHER')]);before=frame.copy(deep=True)
    p=pp.plan(holdings(),frame,cash=200,history=history(['HALO','OTHER']),rules=loose(),now=NOW)
    assert all(r['Änderung pp']==2 for r in p['rows'])
    assert p['cash_next_pct']==pytest.approx(16)
    pd.testing.assert_frame_equal(before,frame)


@pytest.mark.parametrize('bad_crv',[None,.5])
def test_missing_or_poor_crv_never_promotes_a_green_name(bad_crv):
    p=pp.plan(holdings(),pd.DataFrame([scan(crv=bad_crv),scan('OTHER',crv=bad_crv)]),cash=200,
              history=history(['HALO','OTHER']),rules=loose(),now=NOW)
    assert all(r['Änderung pp']==0 for r in p['rows'])


def test_same_daily_bar_repeatedly_saved_counts_once():
    s={'HALO':pp.signal(scan(),now=NOW)};h=pp.observations({},s,now=NOW)
    for _ in range(10):h=pp.observations(h,s,now=NOW)
    assert len(h['HALO'])==1 and pp.persistence(h,'HALO',DATE,'increase',2)==1
    p=pp.plan(holdings(),pd.DataFrame([scan(),scan('OTHER')]),cash=200,history=h,rules=loose(),now=NOW)
    assert all(r['Änderung pp']==0 for r in p['rows'])


def test_confirmation_requires_consecutive_matching_fresh_daily_observations():
    h=history(['HALO']);h['HALO']['2026-12-12']={'state':'hold'}
    assert pp.persistence(h,'HALO',DATE,'increase',2)==0
    assert pp.persistence(history(['HALO'],date='2026-11-20'),'HALO',DATE,'increase',2)==0


def test_all_weak_does_not_reallocate_freed_weight_into_other_weak_names():
    symbols=['A'+chr(65+i) for i in range(15)]
    h=holdings(symbols,[100.]*15,['Group'+str(i//3) for i in range(15)])
    p=pp.plan(h,pd.DataFrame([scan(s,'reduce') for s in symbols]),history=history(symbols,'reduce'),now=NOW)
    assert all(r['Änderung pp']<=0 for r in p['rows'])
    assert p['cash_next_pct']>0 and p['turnover_pct']<=10+1e-8
    assert sum(r['Vorschlag %'] for r in p['rows'])+p['cash_next_pct']==pytest.approx(100)


def test_large_concentrations_show_residual_violation_without_buying_same_group():
    h=holdings(('HALO','OTHER'),(700,300),('Tech','Tech'))
    p=pp.plan(h,pd.DataFrame([scan(),scan('OTHER')]),history=history(['HALO','OTHER']),now=NOW)
    assert all(r['Änderung pp']<=0 for r in p['rows'])
    assert p['warnings'] and p['turnover_pct']<=10


def test_insufficient_cash_and_thresholds_do_not_produce_negative_cash():
    symbols=['A','B','C'];h=holdings(symbols,[300.]*3,['X','Y','Z'])
    p=pp.plan(h,pd.DataFrame([scan(s) for s in symbols]),history=history(symbols),rules=loose(),now=NOW)
    assert p['cash_next_pct']>=-1e-8
    assert all(abs(r['Änderung pp'])<=2+1e-8 for r in p['rows'])


def test_stale_missing_or_duplicate_scan_rows_never_create_buy_signals():
    a=scan();a['__chart_patterns']['basis_date']='2026-12-11'
    assert pp.signal(a,now=NOW)['state']=='unknown'
    p=pp.plan(holdings(),pd.DataFrame([scan(),scan()]),cash=200,history=history(['HALO','OTHER']),rules=loose(),now=NOW)
    assert all(r['Änderung pp']==0 for r in p['rows'])
    assert p['warnings']


@pytest.mark.parametrize('change',['duplicate','negative','nan','no_group','no_money'])
def test_invalid_manual_holdings_are_rejected_without_fabricated_positions(change):
    h=holdings()
    if change=='duplicate':h.loc[1,'Ticker']='HALO'
    elif change=='negative':h.loc[0,'Istwert']=-1
    elif change=='nan':h.loc[0,'Istwert']=np.nan
    elif change=='no_group':h.loc[0,'Gruppe']=''
    else:h['Istwert']=0
    with pytest.raises(ValueError):pp.plan(h,pd.DataFrame([scan()]),now=NOW)


def test_unknown_holdings_preserved_in_output_and_do_not_mix_quote_currencies():
    h=holdings(('MISSING','HALO'),(100.,100.),('Tech','Health'))
    a=scan();a['Kurs']=9999;a['Währung']='USD'
    p=pp.plan(h,pd.DataFrame([a]),rules=loose(),now=NOW,currency='EUR')
    assert len(p['rows'])==2 and p['total']==200 and p['currency']=='EUR'
    assert all(r['Ist %']==50 for r in p['rows'])


def test_owner_scoped_storage_preserves_existing_history_and_never_touches_positions():
    class Storage:
        user_id='owner'
        def __init__(self):self.data={};self.calls=[]
        def load_namespace(self,key,default=None):self.calls.append(('read',key));return deepcopy(self.data.get(key,default))
        def save_namespace(self,key,value):self.calls.append(('write',key));self.data[key]=deepcopy(value);return True
    s=Storage();first=dict(owner='owner',history=history(['HALO']),reviews=[],config={})
    pp.save(s,'Pie',first)
    second=dict(owner='owner',history={'HALO':{DATE:{'state':'increase'}}},reviews=[],config={})
    merged=pp.save(s,'Pie',second)
    assert len(merged['history']['HALO'])==2 and all('pie_plan_v1::' in key for _,key in s.calls)
    s.user_id='other'
    with pytest.raises(ValueError):pp.load(s,'Pie')


def test_different_symbols_or_names_have_different_books():
    assert pp.namespace('Pie A')!=pp.namespace('Pie B')
    with pytest.raises(ValueError):pp.load(SimpleNamespace(user_id=''),'Pie')


def prices(values=(100,100,200,200)):
    return pd.DataFrame({'Datum':pd.bdate_range('2026-12-01',periods=len(values)),'Ticker':['A']*len(values),'TR_Index':values})


def reviews():
    return [dict(generated_at='2026-12-01T22:00Z',weights={'A':0}),dict(generated_at='2026-12-03T22:00Z',weights={'A':100})]


def test_paper_comparison_executes_only_at_next_close_not_signal_close():
    result=compare(prices(),reviews(),equity=100,cost_bps=0)
    assert result['strategies']['Halten']['return_pct']==100
    # Signal on day 1 sells only on day 2's close, before the day-3 jump;
    # day-3 buy is only executed at day 4's close, after that jump.
    assert result['strategies']['Pie-Regeln']['return_pct']==0


def test_paper_costs_are_charged_on_buy_and_sell_and_same_membership_is_required():
    zero=compare(prices(),reviews(),equity=100,cost_bps=0)
    cost=compare(prices(),reviews(),equity=100,cost_bps=100)
    assert cost['strategies']['Pie-Regeln']['return_pct']<zero['strategies']['Pie-Regeln']['return_pct']
    assert cost['strategies']['Pie-Regeln']['cost_index_points']>0
    with pytest.raises(ValueError):compare(prices(),[reviews()[0],dict(generated_at='2026-12-03',weights={'B':100})])


def test_no_backtest_from_single_today_signal_or_incomplete_index_panel():
    with pytest.raises(ValueError):compare(prices(),reviews()[:1])
    f=prices();f=pd.concat([f,pd.DataFrame([{'Datum':'2026-12-01','Ticker':'B','TR_Index':100}])])
    with pytest.raises(ValueError):compare(f,reviews())


def test_pie_ui_is_off_by_default_and_does_not_read_storage_or_scan():
    from modules.pie_planner_ui import render
    class UI:
        def expander(self,*args,**kwargs):return self
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def toggle(self,*args,**kwargs):assert kwargs['value'] is False;return False
    class Storage:
        def __getattr__(self,key):raise AssertionError('No storage or provider while off')
    render(UI(),pd.DataFrame([{'Ticker':'HALO'}]),storage=Storage(),watchlist='Pie')
    source=(Path(__file__).parents[1]/'legacy_app.py').read_text()
    assert '_render_pie_dc(st, _summary_frame_v3021l, storage=_storage_v280, watchlist=selected_watchlist_name, fx_resolver=_v303i_resolve_auto_fx)' in source


@pytest.mark.parametrize('bad',['risk_ticker','risk_date','missing_basis','version','earnings','extended','chart_date'])
def test_unsupported_or_mismatched_entry_evidence_does_not_increase_weights(bad):
    row=scan()
    if bad=='risk_ticker':row['__risk_basis']['ticker']='OTHER'
    elif bad=='risk_date':row['__risk_basis']['data_date']='2026-12-11'
    elif bad=='missing_basis':row.pop('__risk_basis')
    elif bad=='version':row['__risk_basis']['version']='old'
    elif bad=='earnings':row['__diag_setup_earnings_block']=True
    elif bad=='extended':
        from modules.early_reversal import POLICY
        price=row['__chart_patterns']['chart'][-1]['close']
        row['__early_reversal']=dict(policy=POLICY,available=True,state='extended',basis_date=DATE,market='US',
            families=['Kurs','Momentum'],evidence=[dict(family=f,date=DATE) for f in ['Kurs','Momentum']],
            invalidation=price-5,metrics={'price':price})
    else:row['__chart_patterns']['chart'][-1]['date']='2026-12-11'
    h=holdings(('HALO',),(400.,),('Tech',))
    p=pp.plan(h,pd.DataFrame([row]),cash=600,history=history(['HALO']),rules=loose(),now=NOW)
    assert p['rows'][0]['Änderung pp']<=0


def test_random_weight_plans_preserve_cash_step_turnover_and_never_raise_a_weak_name():
    rng=np.random.default_rng(42)
    for _ in range(50):
        n=15;symbols=['T'+chr(65+i) for i in range(n)]
        values=rng.uniform(0,1000,n);states=rng.choice(['increase','reduce','hold'],n)
        h=holdings(symbols,values,['Sector'+str(i%5) for i in range(n)])
        histories={s:{'2026-12-11':{'state':state}} for s,state in zip(symbols,states)}
        p=pp.plan(h,pd.DataFrame([scan(s,state) for s,state in zip(symbols,states)]),cash=200,history=histories,now=NOW)
        assert p['cash_next_pct']>=-1e-8 and p['turnover_pct']<=10+1e-8
        assert sum(r['Vorschlag %'] for r in p['rows'])+p['cash_next_pct']==pytest.approx(100)
        assert all(abs(r['Änderung pp'])<=2+1e-8 for r in p['rows'])
        assert all(r['Vorschlag %']<=10+1e-8 for r in p['rows'] if r['Änderung pp']>1e-8)
        for group in {r['Gruppe'] for r in p['rows']}:
            members=[r for r in p['rows'] if r['Gruppe']==group]
            if any(r['Änderung pp']>1e-8 for r in members):assert sum(r['Vorschlag %'] for r in members)<=30+1e-8
        assert all(r['Änderung pp']<=1e-8 for r in p['rows'] if r['Signal']!='increase')


def test_real_streamlit_workbench_opens_and_renders_a_concrete_paper_plan():
    from streamlit.testing.v1 import AppTest
    script='''import streamlit as st
import pandas as pd
from modules.pie_planner_ui import render
from modules.pie_planner import namespace
class Storage:
    user_id='owner'
    def load_namespace(self,*a,**k):return None
    def save_namespace(self,*a,**k):return True
render(st,pd.DataFrame([{'Ticker':'HALO','__env_sector':'Tech'}]),storage=Storage(),watchlist='Pie')
'''
    app=AppTest.from_string(script).run(timeout=20)
    assert not app.exception and not app.dataframe
    app.toggle[0].set_value(True).run()
    assert not app.exception and len(app.dataframe)==1  # input editor, no money yet
    app.number_input[0].set_value(1000.).run()
    # No selected Pie stock still gives a clear input message, no accidental holdings.
    assert not app.exception and any('Mindestens eine Pie-Aktie' in item.value for item in app.info)


def test_real_workbench_with_saved_manual_holdings_renders_proposals_without_broker_calls():
    from streamlit.testing.v1 import AppTest
    script='''import streamlit as st
import pandas as pd
from hashlib import sha256
from modules.pie_planner_ui import render
key='pie_dc_'+sha256(b'owner|Mein Pie').hexdigest()[:16]
st.session_state.setdefault(key,{'owner':'owner','history':{},'reviews':[],
 'config':{'holdings':[{'Ticker':'HALO','Gruppe':'Tech','Stückzahl':10.}],'cash':100.,'currency':'EUR'}})
class Storage:
    user_id='owner'
    def load_namespace(self,*a,**k):raise AssertionError('No load until explicitly requested')
    def save_namespace(self,*a,**k):raise AssertionError('No save until explicitly requested')
from modules.chart_markets import completed_day
from modules.pie_valuation import build_quote
now=pd.Timestamp.now(tz='UTC');day=completed_day(now,'US').isoformat()
p=dict(policy='chart_patterns_v30.21cm',ticker='HALO',available=True,basis_date=day,chart=[dict(date=day,close=100.)])
q=build_quote(dict(ticker='HALO',info={'currency':'EUR'},history_metadata={'fetched_at':now.isoformat()}),p)
render(st,pd.DataFrame([{'Ticker':'HALO','Ampel':'🔴','__pie_quote':q}]),storage=Storage(),watchlist='Pie')
'''
    app=AppTest.from_string(script).run(timeout=20)
    app.toggle[0].set_value(True).run()
    assert not app.exception and len(app.dataframe)==3
    proposal=app.dataframe[2].value
    assert proposal.iloc[0]['Ticker']=='HALO' and 'Vorschlag %' in proposal
    assert proposal.iloc[0]['Ist %']==pytest.approx(round(1000/1100*100,2))


def test_backend_read_failure_never_overwrites_a_pie_book():
    class Storage:
        user_id='owner'
        def load_result(self,*a,**k):return SimpleNamespace(ok=False,found=False,data=None)
        def save_namespace(self,*a,**k):raise AssertionError('Must not overwrite after failed read')
    with pytest.raises(RuntimeError):pp.save(Storage(),'Pie',{'owner':'owner','history':{},'reviews':[]})


def test_old_losses_with_positive_short_return_do_not_force_reduction():
    r=scan(state='hold');c=np.r_[np.linspace(140,90,88),91.,92.]
    for i,value in enumerate(c):r['__chart_patterns']['chart'][i]['close']=float(value)
    s=pp.signal(r,now=NOW)
    assert s['state']=='hold' and s['regime']=='weak' and 'kein bestätigter neuer Abwärtsimpuls' in s['reason']


def test_nonfinite_total_or_invalid_comparison_costs_are_rejected():
    h=holdings(('HALO','OTHER'),(1e308,1e308),('A','B'))
    with pytest.raises(ValueError):pp.plan(h,pd.DataFrame([scan()]),now=NOW)
    with pytest.raises(ValueError):compare(prices(),reviews(),cost_bps=float('nan'))


def test_cash_reserve_is_not_silently_normalized_back_into_the_pie():
    p=pp.plan(holdings(),pd.DataFrame([scan(),scan('OTHER')]),cash=200,history=history(['HALO','OTHER']),rules=loose(),now=NOW)
    assert sum(r['Pie intern %'] for r in p['rows'])==pytest.approx(100)
    assert sum(r['Vorschlag %'] for r in p['rows'])==pytest.approx(84)
    assert p['cash_next_pct']==pytest.approx(16)
    assert all(r['Pie intern %']!=r['Vorschlag %'] for r in p['rows'])


def test_rounded_internal_pie_weights_sum_to_exactly_one_hundred():
    symbols=['A','B','C'];h=holdings(symbols,[100.]*3,['X','Y','Z'])
    p=pp.plan(h,pd.DataFrame([scan(s,'hold') for s in symbols]),cash=100,rules=loose(),now=NOW)
    assert sum(round(r['Pie intern %']*100) for r in p['rows'])==10000
    assert sorted(r['Pie intern %'] for r in p['rows'])==[33.33,33.33,33.34]


def test_pie_editor_seed_does_not_move_manual_values_to_another_ticker_when_scan_order_changes():
    from modules.pie_planner_ui import _seed
    frame=pd.DataFrame([{'Ticker':'ZZZ','__env_sector':'Tech'},{'Ticker':'AAA','__env_sector':'Health'}])
    config={'holdings':[{'Ticker':'ZZZ','Gruppe':'Tech','Stückzahl':12.34567890123}]}
    first=_seed(frame,config);second=_seed(frame.iloc[::-1],config)
    pd.testing.assert_frame_equal(first,second)
    assert first.loc[first['Ticker']=='ZZZ','Stückzahl'].iloc[0]==12.34567890123
