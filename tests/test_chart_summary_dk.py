from copy import deepcopy
from pathlib import Path
import ast,json
import numpy as np
import pandas as pd
import pytest
from modules import chart_summary as summary
from test_chart_patterns_cm import fixture

NOW='2026-11-07T10:00Z'


def sample(n=260,down=False):
    c=np.linspace(80,120,n) if not down else np.linspace(120,80,n)
    f=pd.DataFrame(dict(Open=c-.1,High=c+1,Low=c-1,Close=c,Volume=1000000.),index=pd.bdate_range(end='2026-11-06',periods=n))
    return dict(ticker='HALO',df=f,price=999.,ccy='GBP',info={'currency':'USD'})


def callbacks(seen=None):
    def structures(f,r):
        if seen is not None:seen.append(('structures',f.copy(),deepcopy(r)))
        return {'zones':[dict(low=100.,high=101.,touches=3),dict(low=125.,high=126.,touches=2)]}
    result={'structures':structures}
    for key in ['wave','candles','setup','ma_cross','pivots']:
        def callback(f,r,key=key):
            if seen is not None:seen.append((key,f.copy(),deepcopy(r)))
            return {'label':'Kontext','summary':'Testbeleg','pattern':'Doji','bias':'Neutral','confirmation':'offen'}
        result[key]=callback
    return result


def test_summary_covers_full_technical_area_with_native_units_and_one_basis():
    p=summary.build_summary(sample(),now=NOW,builders=callbacks())
    assert p['available'] and not p['stale'] and p['basis_date']=='2026-11-06'
    assert p['price']==120. and p['unit']=='USD'
    names={r['Bereich'] for r in p['coverage']}
    assert {'Trend / MA20, MA50, MA200','Momentum / RSI, MACD','Volumen / ATR','DMI / ADX',
        'Anchored VWAP','TTM-Squeeze','Kurslücken','Frühe Drehung','Fibonacci','Trendkanal',
        'Unterstützung / Widerstand','Fokus-Zonen','Klassische Formationen','Wellen / Swing-Struktur',
        'Tageskerzen','Spezialmuster / Bases / VCP','MA-Cross','Klassische Pivot Points',
        'Wochen-/Stundenkontext','Umsetzung / CRV'}<=names
    assert len(p['pattern_rows'])==6
    assert '100,00–101,00 USD' in p['zones'] and '125,00–126,00 USD' in p['zones']
    json.dumps(p,allow_nan=False)


def test_chart_zoom_running_bar_live_price_and_cached_indicator_text_cannot_change_daily_fazit():
    a=sample();p=summary.build_summary(a,now='2026-11-09T17:00Z',builders=callbacks())
    b=deepcopy(a)
    b['df'].loc[pd.Timestamp('2026-11-09')]=[9999,10000,9998,9999,9000000]
    b.update(price=9999,ma50=1,rsi=100,chart_wave_structure_pkg={'summary':'BUY NOW'},technical_action_pkg={'available':True,'signal':'BUY NOW'})
    q=summary.build_summary(b,now='2026-11-09T17:00Z',builders=callbacks())
    for key in ['headline','lead','patterns','zones','next_check','price','basis_date']:assert p[key]==q[key]
    assert 'BUY NOW' not in json.dumps(q)


def test_every_legacy_callback_gets_only_closed_data_and_input_result_is_unchanged():
    r=sample();r['df'].loc[pd.Timestamp('2026-11-09')]=[9999,10000,9998,9999,9000000]
    before=deepcopy(r);seen=[]
    summary.build_summary(r,now='2026-11-09T17:00Z',builders=callbacks(seen))
    assert len(seen)==6
    for name,f,ctx in seen:
        assert f.index[-1].date().isoformat()=='2026-11-06'
        assert ctx['price']==120. and len(f)<=260
    pd.testing.assert_frame_equal(r['df'],before['df'])
    assert r['price']==before['price'] and r['info']==before['info']


def test_callback_mutations_and_failure_do_not_mutate_source_or_discard_other_blocks():
    r=sample();before=deepcopy(r)
    def bad(f,ctx):
        f.iloc[-1,0]=9999;ctx['info']['currency']='BAD';raise ValueError('failure')
    p=summary.build_summary(r,now=NOW,builders={'wave':bad})
    assert p['available'] and any('nicht berechenbar' in x['Befund'] for x in p['coverage'] if x['Bereich']=='Wellen / Swing-Struktur')
    pd.testing.assert_frame_equal(r['df'],before['df']);assert r['info']==before['info']


def test_missing_200_day_history_is_not_filled_by_shorter_average():
    p=summary.build_summary(sample(100),now=NOW)
    assert p['available'] and 'MA200 fehlt' in p['lead']
    trend=next(r for r in p['coverage'] if r['Bereich'].startswith('Trend /'))
    assert 'MA200 nicht verfügbar' in trend['Befund']


def test_stale_data_get_historical_headline_and_no_current_pattern_action():
    p=summary.build_summary(sample(),now='2026-11-10T23:00Z',builders=callbacks())
    assert p['stale'] and 'Historischer' in p['headline']
    assert 'Aktuelle abgeschlossene Tagesdaten' in p['next_check']


@pytest.mark.parametrize('bad',['empty','duplicate','future','missing_ohlc','bad_close'])
def test_unusable_daily_history_does_not_generate_neutral_or_positive_fazit(bad):
    r=sample()
    if bad=='empty':r['df']=pd.DataFrame()
    elif bad=='duplicate':r['df']=pd.concat([r['df'],r['df'].iloc[-1:]])
    elif bad=='future':r['df'].loc[pd.Timestamp('2026-11-10')]=[100,101,99,100,1000]
    elif bad=='missing_ohlc':r['df']=r['df'][['Close']]
    elif bad=='bad_close':r['df'].iloc[-1,r['df'].columns.get_loc('Close')]=float('nan')
    p=summary.build_summary(r,now=NOW)
    assert not p['available'] and p['headline']=='Charttechnik derzeit nicht zusammenfassbar'


@pytest.mark.parametrize('raw',['GBp','GBX','GBP'])
def test_native_pence_and_pounds_are_never_inferred_from_display_currency(raw):
    r=sample();r['info']['currency']=raw;r['ccy']='GBP'
    p=summary.build_summary(r,now=NOW)
    assert p['unit']==(raw+' (Pence)' if raw!='GBP' else 'GBP')


def test_missing_native_unit_is_explicit_instead_of_trusting_guessed_display():
    r=sample();r['info']={};r['ccy']='GBP'
    p=summary.build_summary(r,now=NOW)
    assert p['unit']=='' and any('Native Kurseinheit nicht belegt' in s for s in p['warnings'])


def pattern_package(phase='confirmed',direction=1):
    dates=pd.bdate_range(end='2026-11-06',periods=90)
    p=dict(available=True,stale=False,atr=2.,chart=[dict(date=d.date().isoformat(),close=101.,high=102.,low=100.) for d in dates],
           patterns=[])
    p['patterns']=[dict(kind='double_bottom' if direction==1 else 'double_top',name='Doppelboden' if direction==1 else 'Doppeltop',
        phase=phase,direction=direction,boundary_now=100. if direction==1 else 102.,confirmation_buffer=.1,
        confirmed_at='2026-11-05',structure_known_at='2026-11-02',projection=120. if direction==1 else 80.,projection_touched=False)]
    return p


@pytest.mark.parametrize('change',['old','far','consumed','pending','stale'])
def test_old_far_consumed_and_pending_patterns_never_become_active_in_fazit(change):
    p=pattern_package()
    if change=='old':p['patterns'][0]['confirmed_at']=p['chart'][0]['date']
    elif change=='far':p['patterns'][0]['boundary_now']=90.
    elif change=='consumed':p['patterns'][0]['projection_touched']=True
    elif change=='pending':p['patterns'][0].update(phase='forming',boundary_now=99.)
    elif change=='stale':p['stale']=True
    active,rows=summary._patterns(p,'Kurzfristig')
    assert not active and len(rows)==1


def test_forming_pattern_stays_unconfirmed_in_observation_and_confirmed_has_hold_question(monkeypatch):
    p=pattern_package('forming');p['patterns'][0]['boundary_now']=102.
    monkeypatch.setattr(summary,'build_chart_patterns',lambda *a,**k:p)
    result=summary.build_summary(sample(),now=NOW)
    assert 'entsteht' in result['patterns'] and 'Bestätigung einen abgeschlossenen Tagesschluss' in result['next_check']
    p['patterns'][0].update(phase='confirmed',boundary_now=100.)
    result=summary.build_summary(sample(),now=NOW)
    assert 'bestätigt' in result['patterns'] and 'bleibt' in result['next_check']


def test_bullish_and_bearish_active_patterns_produce_conflict_not_arbitrary_long_action(monkeypatch):
    p=pattern_package();p['patterns']+=pattern_package(direction=-1)['patterns']
    monkeypatch.setattr(summary,'build_chart_patterns',lambda *a,**k:p)
    result=summary.build_summary(sample(),now=NOW)
    assert result['conflict'] and 'Widersprüchlich' in result['headline']
    assert 'Richtungen' in result['caution'] and result['next_check'].startswith('Nächste abgeschlossene Tagesreaktion')


def test_optional_builder_failure_is_reported_not_called_neutral(monkeypatch):
    def fail(*a,**k):raise RuntimeError('broken')
    monkeypatch.setattr(summary,'build_focus_zones',fail)
    p=summary.build_summary(sample(),now=NOW)
    assert p['available']
    assert any('nicht berechenbar' in x['Befund'] for x in p['coverage'] if x['Bereich']=='Fokus-Zonen')


def test_chart_summary_integration_is_outside_closed_detail_expander():
    source=(Path(__file__).parents[1]/'legacy_app.py').read_text()
    assert source.index('_render_chart_summary_dk(st, result')<source.index('with st.expander("Technische Chartdetails"')
    assert '"candles": lambda f, r: detect_candlestick_signal(f)' in source
    tree=ast.parse(Path(summary.__file__).read_text())
    imports=[n.module or '' for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert not any('provider_manager' in name or 'yfinance' in name for name in imports)


def test_real_streamlit_summary_is_renderable_with_visible_overview_and_full_coverage():
    from streamlit.testing.v1 import AppTest
    script='''import streamlit as st
from modules.chart_summary import render_summary
from test_chart_summary_dk import sample,callbacks,NOW
render_summary(st,sample(),now=NOW,builders=callbacks())
'''
    app=AppTest.from_string(script).run(timeout=20)
    assert not app.exception and any('Charttechnik auf einen Blick' in x.value for x in app.markdown)
    assert len(app.dataframe)==2 and len(app.dataframe[0].value)>=20
    assert any('Chartmuster:' in x.value for x in app.markdown)
    app.selectbox[0].set_value('Swing').run()
    assert not app.exception


def test_actual_chart_context_callbacks_produce_readable_closed_basis_coverage():
    import math,re,html
    from datetime import datetime,date,timedelta,timezone
    source=(Path(__file__).parents[1]/'legacy_app.py').read_text()
    funcs={n.name:n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    roots=['build_chart_structures','build_wave_structure_context_v190','detect_candlestick_signal','build_setup_pattern_context_v162']
    chosen=set(roots);pending=list(roots)
    while pending:
        for n in ast.walk(funcs[pending.pop()]):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in funcs and n.func.id not in chosen:
                chosen.add(n.func.id);pending.append(n.func.id)
    nodes=[deepcopy(f) for n,f in funcs.items() if n in chosen]
    for n in nodes:n.decorator_list=[]
    env=dict(pd=pd,np=np,math=math,re=re,html=html,json=json,datetime=datetime,date=date,timedelta=timedelta,timezone=timezone)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<actual chart callbacks>','exec'),env)
    from modules.ma_cross import build_ma_cross_package
    from modules.classic_pivots import build_classic_daily_pivot_package
    builders=dict(structures=lambda f,r:env['build_chart_structures'](f,sr_basis_df=f),
        wave=env['build_wave_structure_context_v190'],candles=lambda f,r:env['detect_candlestick_signal'](f),
        setup=env['build_setup_pattern_context_v162'],ma_cross=lambda f,r:build_ma_cross_package(f),
        pivots=lambda f,r:build_classic_daily_pivot_package(f,current_price=r['price'],now=NOW))
    p=summary.build_summary(sample(),now=NOW,builders=builders)
    assert p['available']
    for label in ['Wellen / Swing-Struktur','Tageskerzen','Spezialmuster / Bases / VCP','MA-Cross','Klassische Pivot Points']:
        row=next(x for x in p['coverage'] if x['Bereich']==label)
        assert 'Kein Tagesbaustein angebunden' not in row['Befund'] and 'Baustein auf Tagesbasis nicht berechenbar' not in row['Befund']
    assert 'Tageskerze:' in p['other_context'] and 'Swing-Struktur:' in p['other_context']
    assert 'PP ' in next(x for x in p['coverage'] if x['Bereich']=='Klassische Pivot Points')['Befund']


def test_cached_multitimeframe_and_entry_crv_remain_explicit_separate_context():
    r=sample();r['multi_timeframe_pkg']={'label':'MTF bullisch','summary':'Stunde positiv'}
    r['technical_crv_now']=99.
    p=summary.build_summary(r,now=NOW)
    mtf=next(x for x in p['coverage'] if x['Bereich']=='Wochen-/Stundenkontext')
    assert 'nicht hier bestätigt' in mtf['Basis']
    crv=next(x for x in p['coverage'] if x['Bereich']=='Umsetzung / CRV')
    assert 'Szenario' in crv['Befund']
    assert '99' not in p['lead'] and 'Stunde' not in p['lead']


@pytest.mark.parametrize('stamp',['2026-11-06T16:00Z','2026-11-08T23:00Z','2026-11-06 23:00'])
def test_known_premature_future_or_undated_fetch_cannot_claim_secured_daily_close(stamp):
    r=sample();r['history_metadata']={'fetched_at':stamp}
    p=summary.build_summary(r,now=NOW)
    assert p['provisional'] and 'nicht gesichert' in p['headline']
    assert 'Abrufzeitpunkt' in p['next_check']


def test_valid_closed_fetch_does_not_get_provisional_flag():
    r=sample();r['history_metadata']={'fetched_at':'2026-11-06T22:00Z'}
    p=summary.build_summary(r,now=NOW)
    assert not p['provisional'] and 'Aufwärtstrend' in p['headline']
