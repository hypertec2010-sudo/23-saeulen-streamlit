from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
import json
import pandas as pd
import pytest
from modules import pie_valuation as pv
from modules import pie_planner as pp
from modules.live_screener_snapshot import dataframe_to_payload, dataframe_from_payload

NOW='2026-12-14T23:00Z'
DATE='2026-12-14'


def row(ticker='HALO',raw='USD',price=120.):
    p=dict(policy='chart_patterns_v30.21cm',ticker=ticker,available=True,stale=False,
           basis_date=DATE,chart=[dict(date=DATE,close=price)])
    r=dict(ticker=ticker,info={'currency':raw},ccy='GBP',price=999.,
           history_metadata={'fetched_at':NOW})
    return dict(Ticker=ticker,__pie_quote=pv.build_quote(r,p))


def holdings(ticker='HALO',quantity=1.234567890123):
    return [dict(Ticker=ticker,Gruppe='Tech',**{pv.QUANTITY:quantity})]


def fx(base='EUR',**rates):
    return dict(base_currency=base,mode='ecb',reference_date=DATE,rates_to_base=rates)


def test_fractional_shares_native_close_and_cross_rate_determine_value():
    h=holdings();r=row();before=deepcopy(h)
    result=pv.value(h,[r],fx=fx(USD=.9),now=NOW)
    assert result['ok'] and result['total']==pytest.approx(1.234567890123*120*.9)
    assert h==before and result['rows'][0]['Kursdatum']==DATE
    assert result['rows'][0]['FX-Datum']==DATE


@pytest.mark.parametrize('raw,expected',[('GBp',12.),('GBX',12.),('GBP',1200.)])
def test_pence_and_pounds_are_distinct_even_when_display_ccy_is_gbp(raw,expected):
    r=row('SHEL.L',raw,1000.)
    result=pv.value(holdings('SHEL.L',1),[r],fx=fx(GBP=1.2),now=NOW)
    assert result['ok'] and result['total']==pytest.approx(expected)


def test_multi_currency_uses_separate_correct_crosses_and_never_blends_prices():
    h=holdings('HALO',2)+holdings('SAP.DE',3)+holdings('SHEL.L',4)
    result=pv.value(h,[row(),row('SAP.DE','EUR',50),row('SHEL.L','GBp',2500)],fx=fx(USD=.9,GBP=1.2),now=NOW)
    assert result['ok'] and result['total']==pytest.approx(216+150+120)
    assert pv.required_currencies(h,[row(),row('SAP.DE','EUR',50),row('SHEL.L','GBp',2500)],now=NOW)==['GBP','USD']


def test_identical_currency_requires_no_fx_package():
    result=pv.value(holdings(),[row(raw='EUR')],now=NOW)
    assert result['ok'] and result['rows'][0]['FX zur Basis']==1
    assert pv.required_currencies(holdings(),[row(raw='EUR')],now=NOW)==[]


def test_zero_is_an_explicit_empty_position_not_a_missing_quantity():
    result=pv.value(holdings(quantity=0),[],now=NOW)
    assert result['ok'] and result['total']==0
    assert pv.required_currencies(holdings(quantity=0),[],now=NOW)==[]


@pytest.mark.parametrize('qty',[None,float('nan'),float('inf'),-1,True,'unknown'])
def test_missing_or_invalid_shares_do_not_become_zero(qty):
    with pytest.raises(ValueError):pv.value(holdings(quantity=qty),[row()],fx=fx(USD=.9),now=NOW)


def test_partial_coverage_blocks_entire_total_and_all_planner_inputs():
    h=holdings()+holdings('MISSING',10)
    result=pv.value(h,[row()],fx=fx(USD=.9),now=NOW)
    assert not result['ok'] and result['holdings']==[] and result['total'] is None
    assert len(result['rows'])==2 and result['rows'][1]['Istwert EUR'] is None


@pytest.mark.parametrize('mutation',['missing','ticker','policy','duplicate','stale','future','partial','fetched_future','fetched_missing','bad_scale','bad_price','raw_missing'])
def test_unreliable_quote_never_counts_as_current_value(mutation):
    r=row();q=r['__pie_quote'];rows=[r]
    if mutation=='missing':r.pop('__pie_quote')
    elif mutation=='ticker':q['ticker']='OTHER'
    elif mutation=='policy':q['policy']='old'
    elif mutation=='duplicate':rows.append(deepcopy(r))
    elif mutation=='stale':q['basis_date']='2026-12-11'
    elif mutation=='future':q['basis_date']='2026-12-15'
    elif mutation=='partial':q['fetched_at']='2026-12-14T20:00Z'
    elif mutation=='fetched_future':q['fetched_at']='2026-12-15T20:00Z'
    elif mutation=='fetched_missing':q['fetched_at']=''
    elif mutation=='bad_scale':q['unit_scale']=.01
    elif mutation=='bad_price':q['price']=float('nan')
    elif mutation=='raw_missing':q['raw_currency']=''
    result=pv.value(holdings(),rows,fx=fx(USD=.9),now=NOW)
    assert not result['ok'] and result['total'] is None
    assert pv.required_currencies(holdings(),rows,now=NOW)==[]


@pytest.mark.parametrize('mutation',['missing','wrong_base','future','stale','flagged','absent_rate','zero','nan','unavailable'])
def test_bad_fx_blocks_without_identity_fallback(mutation):
    f=fx(USD=.9)
    if mutation=='missing':f=None
    elif mutation=='wrong_base':f['base_currency']='GBP'
    elif mutation=='future':f['reference_date']='2026-12-16'
    elif mutation=='stale':f['reference_date']='2026-12-04'
    elif mutation=='flagged':f['reference_too_old']=True
    elif mutation=='absent_rate':f['rates_to_base']={}
    elif mutation=='zero':f['rates_to_base']['USD']=0
    elif mutation=='nan':f['rates_to_base']['USD']=float('nan')
    elif mutation=='unavailable':f['mode']='unavailable'
    result=pv.value(holdings(),[row()],fx=f,now=NOW)
    assert not result['ok'] and result['holdings']==[]


def test_dated_last_good_fx_is_explicit_in_table():
    f=fx(USD=.9);f.update(mode='last_good',reference_date='2026-12-11')
    result=pv.value(holdings(),[row()],fx=f,now=NOW)
    assert result['ok'] and 'Ersatzstand' in result['rows'][0]['FX-Quelle']
    assert result['rows'][0]['FX-Datum']=='2026-12-11'


def test_quote_builder_never_uses_inferred_display_currency_or_live_price():
    p=dict(policy='chart_patterns_v30.21cm',ticker='HALO',available=True,basis_date=DATE,chart=[{'date':DATE,'close':100}])
    q=pv.build_quote(dict(ticker='HALO',ccy='USD',price=999),p)
    assert not q['available']
    q=pv.build_quote(dict(ticker='HALO',info={'currency':'USD'},ccy='EUR',price=999),p)
    assert q['available'] and q['price']==100 and q['raw_currency']=='USD'
    p['chart'][-1]['date']='2026-12-11'
    assert not pv.build_quote(dict(ticker='HALO',info={'currency':'USD'}),p)['available']


def test_old_manual_value_requires_explicit_migration_and_keeps_stable_ticker_mapping():
    from modules.pie_planner_ui import _seed
    frame=pd.DataFrame([{'Ticker':'ZZZ'},{'Ticker':'AAA'}]);config={'holdings':[{'Ticker':'ZZZ','Gruppe':'Tech','Istwert':1234.}]}
    seed=_seed(frame,config)
    pd.testing.assert_frame_equal(seed,_seed(frame.iloc[::-1],config))
    old=seed[seed['Ticker']=='ZZZ'].iloc[0]
    assert old['Im Pie'] and pd.isna(old[pv.QUANTITY]) and 'Istwert' not in seed
    with pytest.raises(ValueError):pv.clean_holdings(seed[seed['Im Pie']])
    assert config['holdings'][0]['Istwert']==1234.


def test_shares_persist_precisely_and_proposal_does_not_replace_them():
    class Storage:
        user_id='owner';data=None
        def load_namespace(self,*a,**k):return deepcopy(self.data)
        def save_namespace(self,ns,data):self.data=json.loads(json.dumps(data));return True
    storage=Storage();h=holdings()
    pp.save(storage,'Pie',dict(owner='owner',config=dict(input_mode='shares',holdings=h),history={},reviews=[]))
    assert pp.load(storage,'Pie')['config']['holdings']==h
    assert pp.load(storage,'Pie')['config']['holdings'][0][pv.QUANTITY]==1.234567890123


def test_snapshot_and_real_history_cleanup_preserve_native_quote(monkeypatch):
    from modules import live_monitor as lm
    class State(dict):
        __getattr__=dict.__getitem__
        __setattr__=dict.__setitem__
    monkeypatch.setattr(lm,'st',SimpleNamespace(session_state=State()))
    monkeypatch.setattr(lm,'get_current_berlin_time',lambda:datetime(2026,12,14,23),raising=False)
    monkeypatch.setattr(lm,'_v227_load_persistent_live_history',lambda:({},[]))
    monkeypatch.setattr(lm,'_v227_save_persistent_live_history',lambda *args:None)
    monkeypatch.setattr(lm,'_v2416_log_event',lambda **kwargs:None,raising=False)
    r=row();r.update(Kurs=120.,Ampel='🔴',Status='Abwarten',**{'Live-Score':'20/100'})
    frame,_=lm.apply_live_watchlist_status_history_v220(pd.DataFrame([r]),watchlist_name='QuantityTest')
    restored=dataframe_from_payload(dataframe_to_payload(frame))
    assert restored.iloc[0]['__pie_quote']==r['__pie_quote']
    assert pv.value(holdings(),restored,fx=fx(USD=.9),now=NOW)['ok']
    source=(Path(__file__).parents[1]/'modules/live_monitor.py').read_text()
    assert '"__pie_quote": _pie_quote_dd(r, _chart_patterns_cm)' in source


def test_shares_valuation_has_no_provider_dependencies():
    import ast
    source=Path(pv.__file__).read_text();tree=ast.parse(source)
    names=[node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
    assert not any(n and any(s in n for s in ['provider_manager','yfinance','requests']) for n in names)
    assert 'download(' not in source


def _ui_script(*,legacy=False,foreign=False):
    qty="'Istwert':1000." if legacy else "'Stückzahl':10.123456789123"
    return """import streamlit as st
import pandas as pd
from hashlib import sha256
from copy import deepcopy
from modules.pie_planner_ui import render
from modules.chart_markets import completed_day
from modules.pie_valuation import build_quote
key='pie_dc_'+sha256(b'owner|Mein Pie').hexdigest()[:16]
st.session_state.setdefault(key,{'owner':'owner','history':{},'reviews':[],
 'config':{'holdings':[{'Ticker':'HALO','Gruppe':'Tech',"""+qty+"""}],'cash':100.,'currency':'EUR'}})
class Storage:
    user_id='owner'
    def load_namespace(self,*a,**k):return st.session_state.get('saved')
    def save_namespace(self,ns,data):st.session_state.saved=deepcopy(data);return True
now=pd.Timestamp.now(tz='UTC');day=completed_day(now,'US').isoformat()
p=dict(policy='chart_patterns_v30.21cm',ticker='HALO',available=True,basis_date=day,chart=[dict(date=day,close=100.)])
q=build_quote(dict(ticker='HALO',info={'currency':"""+repr('USD' if foreign else 'EUR')+"""},history_metadata={'fetched_at':now.isoformat()}),p)
def resolve(currencies,base_currency):
    st.session_state.fx_calls=st.session_state.get('fx_calls',0)+1
    assert currencies==['USD'] and base_currency=='EUR'
    return dict(mode='ecb',reference_date=now.tz_convert('Europe/Berlin').date().isoformat(),rates_to_base={'USD':.9})
render(st,pd.DataFrame([{'Ticker':'HALO','Ampel':'🔴','__pie_quote':q}]),storage=Storage(),watchlist='Pie',fx_resolver=resolve)
"""


def test_real_ui_foreign_shares_calls_one_batched_fx_and_saves_actual_shares_not_proposed_weights():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string(_ui_script(foreign=True)).run(timeout=20)
    assert not app.exception and 'fx_calls' not in app.session_state
    app.toggle[0].set_value(True).run()
    assert not app.exception and app.session_state['fx_calls']==1
    assert len(app.dataframe)==3
    assert app.dataframe[1].value.iloc[0]['Istwert EUR']==pytest.approx(10.123456789123*90)
    next(b for b in app.button if b.label=='Pie und diesen Prüfstand speichern').click().run()
    assert not app.exception
    saved=app.session_state['saved']
    assert saved['config']['input_mode']=='shares'
    assert saved['config']['holdings'][0]['Stückzahl']==10.123456789123
    assert 'Istwert' not in saved['config']['holdings'][0]
    assert saved['reviews'][-1]['valuation']['rows'][0]['FX-Quelle']=='ECB-Referenzkurs'


def test_real_ui_legacy_money_requires_shares_and_never_resolves_fx_or_generates_proposal():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string(_ui_script(legacy=True,foreign=True)).run(timeout=20)
    app.toggle[0].set_value(True).run()
    assert not app.exception and 'fx_calls' not in app.session_state
    assert len(app.dataframe)==1
    assert any('manuelle Istwerte' in item.value for item in app.info)
    assert not any(b.label=='Pie und diesen Prüfstand speichern' for b in app.button)


def test_real_ui_same_currency_no_fx_and_missing_quote_still_allows_shares_to_be_saved():
    from streamlit.testing.v1 import AppTest
    script=_ui_script().replace("'__pie_quote':q", "'__pie_quote':None")
    app=AppTest.from_string(script).run(timeout=20)
    app.toggle[0].set_value(True).run()
    assert not app.exception and 'fx_calls' not in app.session_state
    assert len(app.dataframe)==2 and any('Gesamtbewertung' in item.value for item in app.warning)
    next(b for b in app.button if b.label=='Bestand und Regeln speichern').click().run()
    assert not app.exception
    assert app.session_state['saved']['config']['holdings'][0]['Stückzahl']==10.123456789123
    assert app.session_state['saved']['reviews']==[]


def test_real_ui_base_currency_change_resets_cash_instead_of_relabelling_existing_money():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string(_ui_script()).run(timeout=20)
    app.toggle[0].set_value(True).run()
    app.selectbox[0].set_value('CHF').run()
    assert not app.exception
    cash=next(w for w in app.number_input if w.label.startswith('Freie Liquidität'))
    assert cash.value==0. and 'CHF' in cash.label
    assert any('Basiswährung geändert' in w.value for w in app.warning)
