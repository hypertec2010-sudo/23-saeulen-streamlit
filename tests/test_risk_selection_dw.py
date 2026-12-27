from copy import deepcopy
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_risk_comparison_dv import rc, risk, setup, NOW, empty


def screenshot_case(ticker,lamp):
    # Synthetic bars matching the two screenshot levels, not historical prices.
    row=setup(ticker,lamp)
    dell=ticker=='DELL'
    close,level,low=(369.71,387.49,335.33) if dell else (284.53,290.34,273.81)
    bars=row['__chart_patterns']['chart']
    volumes=row[rc.op.KEY]['volumes']
    row[rc.op.KEY]['bench']={}
    for bar in bars:
        bar.update(open=close-5,close=close-5,high=level,low=low-30)
        volumes[bar['date']]=100.
    for bar in bars[-5:]:
        bar.update(open=close-1,close=close,high=close+1,low=low)
        volumes[bar['date']]=60. if dell else 100.
    if dell:bars[-36]['high']=502.
    row.update(Kurs=close)
    return row


def test_screenshot_both_available_with_single_signal():
    frame=pd.DataFrame([dict(Ticker='AVGO',Ampel='🟡'),screenshot_case('DELL','🔴'),screenshot_case('IBM','🟡')])
    pool=rc.candidates(frame,None,empty(),NOW)
    assert [row['Ticker'] for _,row,_ in pool]==['DELL','IBM','AVGO']
    assert [label.split(' · Hauptampel')[0] for label,_,_ in pool[:2]]==['DELL · Swing 🟢','IBM · Swing 🟡']
    assert rc.filter_pool(pool,'Mit Hinweis')==rc.filter_pool(pool,'Swing')==pool[:2]
    assert not rc.filter_pool(pool,'Kurzfrist') and not rc.filter_pool(pool,'Ab Erhöht')
    for (_,row,c),expected in zip(pool,[(387.49,335.33,502.),(290.34,273.81,None)]):
        assert list(c['plans'])==['Swing']
        assert c['plans']['Swing']['signals']==['Ausbruchsvorbereitung']
        info=rc.compare(row['__risk_basis'],c,50000,.5,12)[2]
        assert (info['Einstieg'],info['Stop'],info['Ziel'])==expected
        assert info['Risiko']<=250


@pytest.mark.parametrize('lamp',['🔴','⚪'])
def test_observation_alone_visible_and_unusable_excluded(lamp):
    row=screenshot_case('IBM',lamp)
    before=deepcopy(row)
    assert len(rc.candidates(pd.DataFrame([row]),None,empty(),NOW))==1
    assert row==before
    assert not rc.candidates(pd.DataFrame([row]),pd.DataFrame({'Ticker':['IBM']}),empty(),NOW)
    row['__chart_patterns']['stale']=True
    assert not rc.candidates(pd.DataFrame([row]),None,empty(),NOW)
    row['__chart_patterns']['stale']=False
    del row['__risk_basis']
    missing=[]
    assert not rc.candidates(pd.DataFrame([row]),None,empty(),NOW,missing=missing)
    assert missing==['IBM']


def test_streamlit_filter_and_swing():
    app=AppTest.from_string("""
import streamlit as st
from test_risk_selection_dw import *
frame=pd.DataFrame([dict(Ticker='AVGO',Ampel='🟡'),screenshot_case('DELL','⚪'),screenshot_case('IBM','🟡')])
pool=rc.select_pool(st,rc.candidates(frame,None,empty(),NOW))
if pool:
    options=[item[0] for item in pool]
    selected=st.selectbox('Setup auswählen',options)
    _,r,c=pool[options.index(selected)]
    risk.render_snapshot_calculator(st,r,comparison=c)
""").run(timeout=20)
    assert not app.exception
    app.radio[0].set_value('Mit Hinweis').run()
    assert len(app.selectbox[0].options)==2
    for i,level in enumerate([387.49,290.34]):
        app.selectbox[0].select(app.selectbox[0].options[i]).run()
        assert 'Swing' in app.selectbox[1].options and 'Kurzfrist' not in app.selectbox[1].options
        app.selectbox[1].select('Swing').run()
        assert not app.exception and app.dataframe[0].value.iloc[2]['Einstieg']==level
