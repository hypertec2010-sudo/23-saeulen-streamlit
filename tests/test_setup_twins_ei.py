from copy import deepcopy
import json
import socket
import pandas as pd
import pytest
from modules import setup_twins as ei, phase_history as hist, phase_one as ph, opportunities as op
from test_phase_eh import panel, NOW, TICKERS


def event(t='AAA', day='2026-10-01', end='2026-10-08', ret=2):
    return dict(ticker=t,day=day,market='US',scores={'Kurzfrist':70,'Swing':60},
        full=None,full_tags=[],tags=['Alle','Phase · Test','Setup · Test'],green=t=='AAA',
        vector=[1,2,3,1,.6,None],size=8,results={'5':ret},end={'5':end},benchmark={'5':1},index='SPY')


def test_stats():
    r=ei.stats([4.1,-1.9,.1],10)
    assert r['Erwartungswert %']==pytest.approx(2/3)
    assert r['Positiv %']==pytest.approx(100/3)
    assert r['Ø Gewinn %']==pytest.approx(4) and r['Ø Verlust %']==-2
    assert ei.stats([],10)['Erwartungswert %'] is None
    assert ei.stats([-1],10)['Ø Gewinn %'] is None


def test_recorded_twins_no_lookahead_and_no_overlapping_outcomes():
    base=event('BBB','2026-11-06','2026-11-13')
    past=event()
    history=[past,event(day='2026-10-02',end='2026-10-09',ret=300),
             event('CCC',end=base['day']),base,dict(event('DDD'),market='XETRA'),
             dict(event('EEE'),tags=['Alle','Setup · Test']),dict(event('FFF'),scores={'Kurzfrist':81}),
             dict(event('GGG'),error='gap'),dict(event('HHH'),vector=None)]
    h=dict(enumerate(history))
    found=ei.twins(h,base,5,'Kurzfrist')
    assert len(found)==1 and found[0]['Brutto %']==2
    assert not ei.twins(h,base,5,'Kurzfrist',True)
    past['results']['5']=-100
    assert ei.twins(h,base,5,'Kurzfrist')[0]['Aktie']=='AAA'


def test_matched_benchmarks_and_coverage():
    h={t:event(t,ret=4 if t=='AAA' else 0) for t in TICKERS}
    def report():return next(r for r in ei.compare(h,5,10) if r['Gruppe']=='Alle')
    r=report()
    assert r['Grün PP']==pytest.approx(-3.6)
    assert r['Halten PP']==pytest.approx(-.1)
    assert r['Index PP']==pytest.approx(-.6)
    assert r['Sektor-ETF N']==0
    h['AAA']['green']=None
    assert report()['Grün N']==0 and report()['Halten N']==8
    h['BBB']['end']['5']='2026-10-09'
    assert report()['Halten N']==0
    h['BBB']['results']={}
    assert report()['N']==7 and report()['Offen / ungültig']==1
    assert ei.compare(h,5,10,True)==[]


def test_capture_etf_and_analogues_offline(monkeypatch):
    def offline(*a,**k):raise AssertionError('Network')
    monkeypatch.setattr(socket.socket,'connect',offline)
    rows=panel()
    r=rows[0]
    day='2026-11-06'
    nxt='2026-11-09'
    r[op.KEY].update(etf='XLK',etf_closes={day:200})
    b={'events':{'x':dict(ticker='AAA',day=day,kind='Test')}}
    hist.capture(b,rows,ph.evaluate(rows,NOW),NOW)
    e=b[ph.KEY]['AAA|'+day]
    assert 'Setup · Test' in e['tags']
    for n,found in b[ei.CACHE]['HHH']['matches'].items():
        assert all(end<day for start,end,v in found)
        assert all(i==j or a>=d or b1<=c for i,(a,b1,_) in enumerate(found) for j,(c,d,_) in enumerate(found))
    p=r['__chart_patterns']
    p['basis_date']=nxt
    p['chart'].append(dict(p['chart'][-1],date=nxt))
    r[op.KEY].update(date=nxt,fetched=nxt+'T22:00Z',etf_closes={day:200,nxt:204})
    hist.capture(b,[r],{},pd.Timestamp(nxt+'T23:00Z'))
    assert e['sector_returns']['1']==pytest.approx(2)
    json.dumps(b,allow_nan=False)


def test_chart_selection_and_gaps():
    row=panel()[0]
    x=ph.read_row(row,NOW)
    for b in x['bars']:
        b.update(close=100,high=101,low=99)
    x['vol']={}
    result=ei.chart(x)[1]['5']
    assert len(result)>3 and all(r[2]==0 for r in result)
    del x['bars'][60]
    gap=x['bars'][60]['date']
    assert not any(a<gap<=b for a,b,v in ei.chart(x)[1]['5'])


def test_ui():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from modules.setup_twins import render
render(st,st.session_state.b,'test')
""",default_timeout=20)
    app.session_state.b={ph.KEY:{'a':event(),'b':event('BBB','2026-11-06','2026-11-13')}}
    app.run()
    app.toggle[0].set_value(True)
    app.toggle[1].set_value(True).run()
    app.selectbox[1].select('BBB').run()
    assert not app.exception and len(app.dataframe)==3
    assert 'Grün PP' in app.dataframe[-1].value
