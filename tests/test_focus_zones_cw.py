import ast
import json
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from modules.focus_zones import fibonacci, build_focus_zones, merge_levels, focus_brief, POLICY
from modules.focus_zone_ui import focus_figure
from modules.live_screener_snapshot import dataframe_to_payload, dataframe_from_payload

NOW='2026-11-07T10:00Z'


def sample(down=False):
    c=np.interp(np.arange(120),[0,40,60,85,110,119],[90,95,80,120,105,106])
    f=pd.DataFrame(dict(Open=c-.2,High=c+1,Low=c-1,Close=c,Volume=1e6),index=pd.bdate_range(end='2026-11-06',periods=120))
    if down:
        old=f.copy()
        for col,other in [('Open','Open'),('High','Low'),('Low','High'),('Close','Close')]:f[col]=200-old[other]
    return dict(ticker='HALO',ccy='USD',df=f,price=float(f.Close.iloc[-1]))


def actual(*names):
    tree=ast.parse((Path(__file__).parents[1]/'legacy_app.py').read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    env=dict(pd=pd,np=np)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<actual legacy functions>','exec'),env)
    return env


@pytest.mark.parametrize('down',[False,True])
def test_chronological_confirmed_swing_both_directions(down):
    r=sample(down);before=r['df'].copy();p=fibonacci(r,now=NOW)
    assert p['available'] and p['direction']==(-1 if down else 1)
    assert p['anchor_start']<p['anchor_end']<p['structure_known_at']<=p['basis_date']
    assert p['structure_known_at']>=r['df'].index[113].date().isoformat()
    assert p['anchor_confirmed_at']<=p['structure_known_at']
    assert len(p['levels'])==5 and len(p['extensions'])==2
    assert p['levels'][0]['Kurszone'] == pytest.approx(p['anchor_end_price']-p['direction']*abs(p['anchor_end_price']-p['anchor_start_price'])*.236)
    if down:assert p['confirmation_score']==0 and p['confirmation_label']=='nur beobachten'
    pd.testing.assert_frame_equal(before,r['df']);json.dumps(p,allow_nan=False)


def test_running_candle_and_live_quote_cannot_change_evidence():
    r=sample();a=build_focus_zones(r,now='2026-11-09T15:00Z')
    row=pd.DataFrame(dict(Open=[130.],High=[200.],Low=[10.],Close=[190.],Volume=[1e9]),index=pd.to_datetime(['2026-11-09']))
    r['df']=pd.concat([r['df'],row]);r['price']=190
    b=build_focus_zones(r,now='2026-11-09T15:00Z')
    assert a==b


def test_missing_or_invalid_data_and_unconfirmed_swings_do_not_fabricate_fib():
    assert not fibonacci({'ticker':'HALO'},now=NOW)['available']
    r=sample();r['df'].loc[:,'Close']=-1
    assert not build_focus_zones(r,now=NOW)['available']
    r=sample();r['df']=r['df'].iloc[:40]
    assert not fibonacci(r,now=NOW)['available']
    r=sample();f=r['df'];f.loc[:,['Open','High','Low','Close']]=[100,101,99,100]
    assert not fibonacci(r,now=NOW)['available']


def test_duplicate_family_and_chained_levels_do_not_inflate_confluence():
    level=lambda value,family:dict(price=value,family=family,label=family,date='2026-11-06')
    assert merge_levels([level(100,'Fibonacci'),level(100.1,'Fibonacci')],100,2)==[]
    zones=merge_levels([level(100,'S/R'),level(100.4,'Fibonacci'),level(100.8,'Kanal'),level(101.2,'Gap')],100,2)
    assert all(z['count']==2 for z in zones)
    assert all(max(e['price'] for e in z['evidence'])-min(e['price'] for e in z['evidence'])<=.7 for z in zones)


def test_closed_gap_does_not_survive_as_evidence():
    r=sample();f=r['df'];i=112
    f.loc[f.index[i],['Open','Low','High','Close']]=[140,139,142,141]
    f.loc[f.index[i+1],['Open','Low','High','Close']]=[110,100,111,109]
    p=build_focus_zones(r,now=NOW)
    assert not any(e['family']=='Gap' and e['date']==f.index[i].date().isoformat() for z in p['zones'] for e in z['evidence'])


def test_main_chart_sideways_label_and_same_channel_contributes():
    names=['detect_chart_pivots','cluster_chart_price_levels','fit_chart_line','detect_chart_trend_channel','classify_chart_zones_against_price','build_chart_structures']
    env=actual(*names);builder=env['build_chart_structures']
    r=sample();p=build_focus_zones(r,now=NOW,structure_builder=builder)
    assert p['available']
    f=r['df'].copy();c=100+np.sin(np.arange(len(f)))*.2
    f.loc[:,['Open','High','Low','Close']]=np.column_stack([c,c+.1,c-.1,c])
    s=builder(f)
    assert s['channel']['type']=='sideways'
    assert s['channel']['label']=='Seitwärtskanal'


def test_stale_basis_serialization_brief_and_chart():
    p=build_focus_zones(sample(),now='2026-11-10T23:00Z')
    assert p['stale'] and focus_brief(p).startswith('Alter Stand')
    data={'Fokus-Zone':focus_brief(p),'__focus_zones':p}
    restored=dataframe_from_payload(json.loads(json.dumps(dataframe_to_payload(pd.DataFrame([data])))))
    assert restored.iloc[0]['__focus_zones']==p
    fig=focus_figure(p)
    assert len(fig.layout.shapes or [])==len(p['zones'])
    assert focus_brief(None)=='Neu scannen'


def test_actual_fibonacci_adapter_uses_new_module(monkeypatch):
    import modules.support_map as sm
    monkeypatch.setattr(sm,'utc',lambda value=None:pd.Timestamp(NOW))
    r=sample();env=actual('build_fibonacci_context_v1533')
    p=env['build_fibonacci_context_v1533'](r['df'],r)
    assert p==fibonacci(r,now=NOW)


def test_pipeline_and_screener_and_analysis_are_wired_without_new_requests():
    root=Path(__file__).parents[1];source=(root/'legacy_app.py').read_text()
    assert 'result["focus_zones_pkg"] = build_focus_zones(result, structure_builder=build_chart_structures)' in source
    assert 'render_focus_zones(st, result.get("focus_zones_pkg"))' in source
    assert '"Fokus-Zone", "Fokus-Lesart", "Volatilität"' in source
    monitor=(root/'modules/live_monitor.py').read_text()
    assert '"Fokus-Zone": focus_brief(_focus_cw)' in monitor
    assert '"__focus_zones", "__early_reversal"}' in monitor
    imports=ast.parse((root/'modules/focus_zones.py').read_text())
    assert not any(isinstance(n,ast.Import) and any(a.name in ('yfinance','requests') for a in n.names) for n in ast.walk(imports))


def test_new_unconfirmed_endpoint_cannot_replace_fibonacci_anchor():
    r=sample();before=fibonacci(r,now=NOW)
    r['df'].loc[r['df'].index[-2],['Open','High','Low','Close']]=[125,128,124,127]
    after=fibonacci(r,now=NOW)
    assert (before['anchor_start'],before['anchor_end'])==(after['anchor_start'],after['anchor_end'])


def test_break_of_swing_origin_removes_old_fibonacci_evidence():
    r=sample();r['df'].loc[r['df'].index[-1],['Open','High','Low','Close']]=[78,79,74,75]
    p=fibonacci(r,now=NOW)
    assert not p['available'] and not p['levels'] and 'gebrochen' in p['summary']


def test_actual_shared_pipeline_attaches_focus_before_cached_return(monkeypatch):
    import modules.support_map as sm
    monkeypatch.setattr(sm,'utc',lambda value=None:pd.Timestamp(NOW))
    names=['_v3021ah_attach_shared_signal_packages','detect_chart_pivots','cluster_chart_price_levels','fit_chart_line',
           'detect_chart_trend_channel','classify_chart_zones_against_price','build_chart_structures']
    env=actual(*names);r=sample()
    r.update(signal_package_source='shared-operational-v30.21bv',timing_action_confidence_pkg={'score':60},
             trigger_confluence_pkg={'score':60},fibonacci_context_pkg=fibonacci(r,now=NOW))
    p=env['_v3021ah_attach_shared_signal_packages'](r)
    assert p['focus_zones_pkg']['available'] and p['focus_zones_pkg']['basis_date']=='2026-11-06'
    assert p['timing_action_confidence_pkg']['score']==60


def test_focus_ui_renders_evidence_and_plot():
    from modules.focus_zone_ui import render_focus_zones
    class UI:
        def __init__(self):self.tables=[];self.figures=[]
        def expander(self,*args,**kwargs):return self
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def radio(self,label,options,**kwargs):return options[0]
        def caption(self,*args):pass
        def write(self,*args):pass
        def info(self,*args):pass
        def warning(self,*args):pass
        def markdown(self,*args):pass
        def dataframe(self,value,**kwargs):self.tables.append(value)
        def plotly_chart(self,value,**kwargs):self.figures.append(value)
    r=sample();f=r['df']
    f.loc[:,['Open','High','Low','Close']]=[109.,109.1,108.9,109.]
    for i in (20,50):f.loc[f.index[i],'High']=109.3
    for i in (35,65):f.loc[f.index[i],'Low']=108.7
    p=build_focus_zones(r,now=NOW)
    assert p['zones'] and any('S/R' in z['families'] and 'Durchschnitt' in z['families'] for z in p['zones'])
    ui=UI();render_focus_zones(ui,p)
    assert len(ui.figures)==1 and len(ui.tables)==1+len(p['zones'])
