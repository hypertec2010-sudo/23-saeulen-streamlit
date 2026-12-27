import ast
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from modules.early_reversal import build_early_reversal,fields,attach_fields,early_candidates,POLICY,rsi_series
from modules.chart_patterns import POLICY as CP_POLICY
from modules.live_screener_snapshot import dataframe_to_payload,dataframe_from_payload

NOW='2026-11-07T12:00Z'


def recovery(*,price=99,volume=1.5e6,tail=None):
    c=np.r_[np.linspace(140,101,112),tail if tail is not None else [100,98,96,95,95.5,96,97,price]]
    f=pd.DataFrame(dict(Open=c-.3,High=c+.5,Low=c-.5,Close=c,Volume=1e6),index=pd.bdate_range(end='2026-11-06',periods=120))
    f.loc[f.index[-1],'Volume']=volume
    return dict(ticker='HALO',df=f,price=float(c[-1]),ccy='USD',valid_trade_setup=False,investment=20,grade='F',entry_hard_gate=True)


def pattern(r,*,kind='double_bottom',phase='forming',line=100,day='2026-11-06',consumed=False):
    return dict(policy=CP_POLICY,available=True,ticker=r['ticker'],basis_date='2026-11-06',patterns=[dict(kind=kind,name=kind,
        phase=phase,projection_touched=consumed,boundary_now=line,confirmation_buffer=.1,confirmed_at=day)])


def test_red_main_assessment_can_have_green_early_reversal_below_falling_ma50():
    r=recovery();before=deepcopy(r);p=build_early_reversal(r,now=NOW)
    assert p['state']=='early' and p['label'].startswith('🟢')
    assert p['metrics']['price']<p['metrics']['ma50'] and 'Abwärtstrend' in p['trend_context']
    assert p['metrics']['price_break'] and set(p['families'])=={'Kurs','Momentum','Volumen'}
    assert p['confirmation']<p['metrics']['price'] and p['next_check'].startswith('Halten über')
    assert r['valid_trade_setup'] is False and r['grade']=='F'
    pd.testing.assert_frame_equal(before['df'],r['df'])
    for key in r:
        if key!='df':assert r[key]==before[key]
    json.dumps(p,allow_nan=False)


def test_two_hint_families_stay_yellow_and_rsi_macd_are_not_double_counted():
    r=recovery(volume=1e6,price=101);p=build_early_reversal(r,now=NOW)
    assert p['state']=='watch' and p['label'].startswith('🟡')
    assert p['families'].count('Momentum')==1
    assert len([e for e in p['evidence'] if e['family']=='Momentum'])>=2
    assert 'Volumen' not in p['families']


def test_oversold_and_falling_prices_never_create_a_positive_lamp():
    r=recovery();c=np.linspace(140,80,120)
    for k,offset in [('Open',.2),('High',.5),('Low',-.5),('Close',0)]:r['df'][k]=c+offset
    p=build_early_reversal(r,now=NOW)
    assert p['metrics']['rsi14']==0 and p['state']=='weak'
    assert 'Kurs' not in p['families'] and not p['label'].startswith(('🟡','🟢'))


def test_existing_uptrend_is_not_mislabeled_as_a_new_reversal():
    r=recovery();c=np.linspace(80,140,120)
    for k,offset in [('Open',-.2),('High',.5),('Low',-.5),('Close',0)]:r['df'][k]=c+offset
    p=build_early_reversal(r,now=NOW)
    assert not p['metrics']['recent_decline'] and p['state']=='none'


def test_late_explosive_rebound_is_orange_not_green():
    p=build_early_reversal(recovery(price=110),now=NOW)
    assert p['state']=='extended' and p['label'].startswith('🟠')


def test_one_day_reaction_without_fresh_price_break_is_only_a_watch():
    r=recovery(price=97.8);r['df'].loc[r['df'].index[-3],'High']=100
    p=build_early_reversal(r,now=NOW)
    assert 'Kurs' in p['families'] and not p['metrics']['price_break'] and p['state']=='watch'


def test_ema_reclaim_can_confirm_early_turn_before_five_day_high_is_broken():
    r=recovery(tail=[100,98,96,95,95.5,98,100,101]);r['df'].loc[r['df'].index[-4],'High']=104
    p=build_early_reversal(r,now=NOW)
    assert p['state']=='early' and p['metrics']['price_break']
    assert any('zwei Schlüsse über EMA10' in e['text'] for e in p['evidence'])
    assert p['confirmation']==p['metrics']['ema10']


@pytest.mark.parametrize('mode',['missing','zero','nan'])
def test_missing_volume_never_silently_becomes_positive_volume(mode):
    r=recovery(price=101)
    if mode=='missing':r['df']=r['df'].drop(columns='Volume')
    elif mode=='zero':r['df'].loc[r['df'].index[-3],'Volume']=0
    else:r['df'].loc[r['df'].index[-3],'Volume']=np.nan
    p=build_early_reversal(r,now=NOW)
    assert p['state']=='watch' and p['metrics']['volume_ratio'] is None
    assert 'Volumen' not in p['families'] and any('Volumen nicht prüfbar' in w for w in p['warnings'])


@pytest.mark.parametrize('kind',['double_bottom','inverse_head_shoulders'])
def test_nearby_forming_reversal_patterns_add_one_family(kind):
    r=recovery(volume=1e6);p=build_early_reversal(r,now=NOW,pattern_package=pattern(r,kind=kind))
    assert p['state']=='early' and p['families'].count('Umkehrmuster')==1
    assert p['pattern_names']==[kind]


@pytest.mark.parametrize('change',['far','old','consumed','bearish','continuation','wrong_basis','wrong_ticker','wrong_policy'])
def test_unusable_patterns_do_not_promote_the_early_lamp(change):
    r=recovery(volume=1e6);pkg=pattern(r)
    if change=='far':pkg['patterns'][0]['boundary_now']=130
    elif change=='old':pkg['patterns'][0].update(phase='confirmed',confirmed_at='2026-10-01')
    elif change=='consumed':pkg['patterns'][0]['projection_touched']=True
    elif change=='bearish':pkg['patterns'][0]['kind']='double_top'
    elif change=='continuation':pkg['patterns'][0]['kind']='bull_flag'
    elif change=='wrong_basis':pkg['basis_date']='2026-11-05'
    elif change=='wrong_ticker':pkg['ticker']='OTHER'
    else:pkg['policy']='old'
    p=build_early_reversal(r,now=NOW,pattern_package=pkg)
    assert p['state']=='watch' and not p['pattern_names'] and 'Umkehrmuster' not in p['families']


def test_fresh_confirmed_reversal_can_contribute_without_inventing_gain_probability():
    r=recovery(volume=1e6);p=build_early_reversal(r,now=NOW,pattern_package=pattern(r,phase='confirmed'))
    assert p['state']=='early' and 'Umkehrmuster' in p['families']
    assert not any(k in p for k in ('win_probability','score','target','stop','buy','valid_trade_setup'))


def test_live_quote_and_running_day_cannot_change_the_daily_lamp():
    r=recovery();a=build_early_reversal(r,now='2026-11-09T16:00Z')
    extra=pd.DataFrame(dict(Open=[100],High=[180],Low=[40],Close=[170],Volume=[1e9]),index=pd.to_datetime(['2026-11-09']))
    r['df']=pd.concat([r['df'],extra]);r['price']=170
    assert build_early_reversal(r,now='2026-11-09T16:00Z')==a


def test_stale_history_and_bad_history_are_explicit_not_positive():
    r=recovery();p=build_early_reversal(r,now='2026-11-11T23:00Z')
    assert p['state']=='stale' and p['confirmation'] is None and not p['label'].startswith(('🟢','🟡'))
    r['df'].iloc[-2,r['df'].columns.get_loc('Low')]=np.nan
    assert build_early_reversal(r,now=NOW)['state']=='unavailable'
    assert build_early_reversal({'ticker':'HALO'},now=NOW)['state']=='unavailable'


def test_earnings_and_nearby_resistance_remain_visible_without_rewriting_signal():
    r=recovery();r.update(has_upcoming_earnings=True,days_earn=3,focus_zones_pkg={'zones':[{'low':100,'high':100.5}]})
    p=build_early_reversal(r,now=NOW)
    assert p['state']=='early' and any('Earnings' in w for w in p['warnings'])
    assert any('Widerstand' in w for w in p['warnings'])


def test_snapshot_rehydration_and_early_filter_do_not_change_main_red_lamp():
    p=build_early_reversal(recovery(),now=NOW)
    frame=pd.DataFrame([{'Ticker':'HALO','Ampel':'🔴','__early_reversal':p},{'Ticker':'OLD','Ampel':'🟢'}]);before=frame.copy(deep=True)
    enriched=attach_fields(frame)
    restored=dataframe_from_payload(json.loads(json.dumps(dataframe_to_payload(enriched))))
    assert restored.loc[0,'__early_reversal']==p
    assert restored.loc[0,'Ampel']=='🔴' and restored.loc[0,'Frühe Drehung'].startswith('🟢')
    assert early_candidates(restored)['Ticker'].tolist()==['HALO']
    assert fields(None)['Frühe Drehung']=='⚪ Nicht prüfbar'
    pd.testing.assert_frame_equal(before,frame)


def test_rsi_extremes_and_flat_prices_are_defined_without_fake_recovery():
    assert rsi_series(pd.Series([100.]*40)).iloc[-1]==50
    assert rsi_series(pd.Series(range(40))).iloc[-1]==100
    assert rsi_series(pd.Series(range(40,0,-1))).iloc[-1]==0
    r=recovery();r['df'].loc[:,['Open','High','Low','Close']]=[100,101,99,100]
    assert build_early_reversal(r,now=NOW)['state']=='none'


def test_actual_shared_analysis_path_and_display_wiring(monkeypatch):
    import modules.support_map as sm
    from test_focus_zones_cw import actual
    monkeypatch.setattr(sm,'utc',lambda value=None:pd.Timestamp(NOW))
    names=['_v3021ah_attach_shared_signal_packages','detect_chart_pivots','cluster_chart_price_levels','fit_chart_line',
           'detect_chart_trend_channel','classify_chart_zones_against_price','build_chart_structures']
    env=actual(*names);r=recovery()
    r.update(signal_package_source='shared-operational-v30.21bv',timing_action_confidence_pkg={'score':20},
             trigger_confluence_pkg={'score':20},fibonacci_context_pkg={'policy':'focus_zones_v30.21cw'})
    p=env['_v3021ah_attach_shared_signal_packages'](r)
    assert p['early_reversal_pkg']['state']=='early'
    assert p['timing_action_confidence_pkg']['score']==20 and not p['valid_trade_setup']
    root=Path(__file__).parents[1];source=(root/'legacy_app.py').read_text()
    assert '"Name", "Frühe Drehung", "Früh-Grund", "Umfeldrisiko"' in source
    assert 'early_candidates(_desktop_live_display_v304a)' in source
    assert '_early_label_da = html.escape' in source and '{_early_label_da}</div>' in source
    monitor=(root/'modules/live_monitor.py').read_text()
    # Both pieces of evidence must survive cleanup, regardless of set order.
    import ast
    assert any(isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.NotIn)
               and ast.unparse(node.left) == 'str(c)'
               and isinstance(node.comparators[0], ast.Set)
               and {'__early_reversal', '__opportunity_dq'} <= {
                   element.value for element in node.comparators[0].elts
                   if isinstance(element, ast.Constant)}
               for node in ast.walk(ast.parse(monitor)))
    assert 'enriched = attach_early_fields(enriched)' in monitor


def test_screener_detail_ui_explains_independent_lamp_and_next_check():
    from modules.early_reversal_ui import render_screener
    class UI:
        def __init__(self):self.text=[];self.tables=[]
        def expander(self,*args,**kwargs):return self
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def caption(self,text):self.text.append(text)
        def markdown(self,text):self.text.append(text)
        def write(self,text):self.text.append(text)
        def info(self,text):self.text.append(text)
        def json(self,text):pass
        def selectbox(self,label,options,**kwargs):return options[0]
        def dataframe(self,value,**kwargs):self.tables.append(value)
    p=build_early_reversal(recovery(),now=NOW);ui=UI()
    render_screener(ui,pd.DataFrame([{'Ticker':'HALO','__early_reversal':p}]))
    assert any('🟢 Frühe Drehung' in text for text in ui.text) and any('Nächste Prüfung' in text for text in ui.text)
    assert any('keine Kaufampel' in text for text in ui.text) and ui.tables


def test_confirmed_rsi_divergence_uses_no_unconfirmed_right_edge_pivot():
    for second,expected in [(110,True),(117,False)]:
        r=recovery();c=np.interp(np.arange(120),[0,70,90,100,second,119],[180,110,80,100,79,88])
        for key,offset in [('Open',-.2),('High',.5),('Low',-.5),('Close',0)]:r['df'][key]=c+offset
        p=build_early_reversal(r,now=NOW)
        assert any('höherem RSI14' in e['text'] for e in p['evidence']) is expected


def test_new_closing_low_overrides_even_supplied_positive_pattern_hints():
    r=recovery(price=90);p=build_early_reversal(r,now=NOW,pattern_package=pattern(r,phase='confirmed'))
    assert p['state']=='weak' and not p['label'].startswith(('🟡','🟢'))


@pytest.mark.parametrize('suffix',['L','HK','T'])
def test_foreign_daily_markets_use_the_same_early_signal_logic(suffix):
    from modules.chart_markets import MARKETS,calendar
    r=recovery();r['ticker']='TEST.'+suffix
    cal=calendar(MARKETS[suffix][0],2026)
    r['df'].index=cal.sessions[cal.sessions<='2026-11-27'][-len(r['df']):]
    p=build_early_reversal(r,now='2026-11-29T10:00Z')
    assert p['state']=='early' and p['basis_date']=='2026-11-27'


def test_actual_history_cleanup_preserves_red_main_lamp_and_early_evidence(monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace
    from modules import live_monitor as lm
    class State(dict):
        __getattr__=dict.__getitem__
        __setattr__=dict.__setitem__
    monkeypatch.setattr(lm,'st',SimpleNamespace(session_state=State()))
    monkeypatch.setattr(lm,'get_current_berlin_time',lambda:datetime(2026,11,7,12),raising=False)
    monkeypatch.setattr(lm,'_v227_load_persistent_live_history',lambda:({},[]))
    monkeypatch.setattr(lm,'_v227_save_persistent_live_history',lambda *args:None)
    monkeypatch.setattr(lm,'_v2416_log_event',lambda **kwargs:None,raising=False)
    p=build_early_reversal(recovery(),now=NOW)
    raw=pd.DataFrame([{'Ticker':'HALO','Kurs':99.,'Ampel':'🔴','Status':'Abwarten','Live-Score':'20/100','__early_reversal':p}])
    enriched,_=lm.apply_live_watchlist_status_history_v220(raw,watchlist_name='EarlyTest')
    assert enriched.iloc[0]['__early_reversal']==p
    assert enriched.iloc[0]['Ampel']=='🔴' and enriched.iloc[0]['Frühe Drehung'].startswith('🟢')


def test_real_streamlit_detail_view_is_renderable():
    from streamlit.testing.v1 import AppTest
    p=build_early_reversal(recovery(),now=NOW)
    script=f'''
import streamlit as st
import pandas as pd
from modules.early_reversal_ui import render_screener
p={p!r}
render_screener(st,pd.DataFrame([{{'Ticker':'HALO','Ampel':'🔴','__early_reversal':p}}]))
'''
    app=AppTest.from_string(script).run(timeout=20)
    assert not app.exception and len(app.dataframe)==1
    assert len(app.dataframe[0].value)>=3
