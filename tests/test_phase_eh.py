from copy import deepcopy
import json
import socket
import pandas as pd
import pytest
from modules import phase_one as ph, phase_history as hist, opportunities as op
from modules import radar_combined as mix, candidate_radar as radar
from modules import single_opportunities as single
from test_radar_opportunities_dr import store,NOW
from modules.radar_scores import identity
from test_opportunities_dq import sample
from test_single_opportunities_dy import stock
from test_radar_combined_ec import candidate

TICKERS=['AAA','BBB','CCC','DDD','EEE','FFF','GGG','HHH']


def panel():
    out=[]
    for i,t in enumerate(TICKERS):
        x=sample(ticker=t)
        x['__env_sector']='Tech' if i<4 else 'Bank'
        bars=x['__chart_patterns']['chart']
        for j,b in enumerate(bars):
            p=100.+(.5 if i<4 else -.5)*max(0,j-len(bars)+6)
            b.update(open=p,close=p,high=p+(.4 if j>=85 else 3),low=p-(.4 if j>=85 else 3))
            x[op.KEY]['bench'][b['date']]=200.-j
            x[op.KEY]['volumes'][b['date']]=50 if j>=85 else 100
        out.append(x)
    return out


def test_all_signals_and_context(store):
    rows=panel()
    before=deepcopy(rows)
    items=ph.evaluate(rows,NOW,source='US')
    assert rows==before and len(items)==8
    a=items['AAA']
    assert a['size']==8 and a['ma20']==50 and a['ma50']==50
    assert a['leader'] and a['reference']=='SPY' and a['red']==20
    assert a['tight'] and a['quiet'] and a['bias']=='aufwärts'
    assert a['flow']=='Zulegen' and items['HHH']['flow']=='Nachlassen'
    assert items['HHH']['bias']=='abwärts'
    ph.share(store,items,'US')
    one=ph.evaluate(rows[:1],NOW,ph.reference(store),single=True)['AAA']
    assert one['phase']==a['phase'] and one['rotation']==a['rotation'] and one['source']=='US'
    rows[0]['__chart_patterns']['chart'][-1]['close']+=.01
    assert 'phase' not in ph.evaluate(rows[:1],NOW,ph.reference(store),single=True)['AAA']
    json.dumps(items,allow_nan=False)


def test_missing_and_no_spy_fallback():
    rows=panel()
    for r in rows:r[op.KEY]['bench']={}
    assert ph.evaluate(rows,NOW)['AAA']['reference']=='Liste'
    one=ph.evaluate(rows[:1],NOW)['AAA']
    assert 'phase' not in one and 'edge' not in one and 'rotation' not in one
    r=panel()[0]
    r['Ticker']=r['__chart_patterns']['ticker']='AAA.DE'
    assert 'edge' not in ph.evaluate([r],NOW)['AAA.DE']
    r['__chart_patterns']['stale']=True
    assert not ph.evaluate([r],NOW)


def test_equal_score_only():
    a,b=candidate('AAA',80,70),candidate('BBB',80,70)
    b['phase_one']={'leader':True}
    assert mix.shortlist([a,b],1)[0]['ticker']=='BBB'
    a['trading']['Kurzfrist']=81
    assert mix.shortlist([a,b],1)[0]['ticker']=='AAA'


def test_follow_and_no_survivorship():
    rows=panel()
    b={hist.ts.KEY:{t+'|2026-11-06':dict(Kurzfrist=90-i,Swing=55+i) for i,t in enumerate(TICKERS)}}
    items=ph.evaluate(rows,NOW)
    for _ in range(2):hist.capture(b,rows,items,NOW)
    assert len(b[ph.KEY])==8
    day='2026-11-09'
    now=pd.Timestamp(day+'T23:00Z')
    for i,r in enumerate(rows):
        p=r['__chart_patterns']
        p['basis_date']=day
        close=p['chart'][-1]['close']*(1.02 if i<4 else 1)
        p['chart'].append(dict(open=close,high=close+1,low=close-1,close=close,date=day))
        extra=r[op.KEY]
        extra.update(date=day,fetched=day+'T22:00Z')
        extra['bench'][day]=111*1.01
    hist.capture(b,rows[:-1],{},now)
    assert not hist.report(b[ph.KEY],1,10)[0]['Listepaare']
    hist.capture(b,rows,{},now)
    result={r['Gruppe']:r for r in hist.report(b[ph.KEY],1,10)}
    assert result['Alle']['Indexpaare']==8 and result['Alle']['Listepaare']==8
    assert result['Top 5 Kurzfrist']['Messbar']==5
    daily=hist.daily_comparison(b[ph.KEY],1,10)
    assert daily[0]['vs. Liste (PP)']==pytest.approx(.5) and daily[1]['vs. Index (PP)']==pytest.approx(-.7)
    assert result['Erholungsführer']['vs. Index (PP)']==pytest.approx(.9)
    assert result['Erholungsführer']['vs. Liste (PP)']==pytest.approx(.9)
    assert result['Erholungsführer']['Netto %']==pytest.approx(1.9)
    assert not hist.report(b[ph.KEY],5,10)[0]['Messbar']


def test_radar_full_and_single_no_extra_calls(store,monkeypatch):
    def offline(*a,**k):raise AssertionError('external call')
    monkeypatch.setattr(socket.socket,'connect',offline)
    frames={}
    history=[]
    full=[]
    for r in panel():
        f=pd.DataFrame(r['__chart_patterns']['chart']).set_index('date')
        f.index=pd.to_datetime(f.index)
        f.columns=f.columns.str.title()
        f['Volume']=100.
        f.attrs['chsm_history']=dict(fetched_at='2026-11-06T22:00Z')
        frames[r['Ticker']]=f
    def load(t):
        history.append(t)
        return frames[t]
    def analyze(ticker,**kw):
        full.append(ticker)
        return dict(ticker=ticker,df=frames[ticker],price=frames[ticker].Close.iloc[-1],
                    sector='Tech' if ticker<'EEE' else 'Bank',confidence_info={'coverage':1.})
    p=radar.run_two_stage_scan(universe='Eigene Liste',style='Leader',entries=TICKERS,
        history_loader=load, storage=store, clock=lambda:NOW,analyze=analyze,
        decide=lambda *_:dict(grade='A',score=80,bucket='Jetzt prüfbar'),
        entry_package=lambda *_:dict(price=100.,stop=97.,tp1=110.,crv=3.,entry_zone='99–100',entry_distance_pct=0.))
    assert history==TICKERS and len(full)==8 and p['signals_saved']
    assert all(r['phase_one']['size']==8 and r['phase_one']['flow'] for r in p['preselection'])
    assert len(op.read(store,identity(p),True)[1][ph.KEY])==8
    assert hist.report(op.read(store,identity(p),True)[1][ph.KEY],5,10,True)
    result=analyze('AAA')
    result['history_metadata']=frames['AAA'].attrs['chsm_history']
    out=single.prepare(result,70,store,capture=True,now=NOW)
    assert out['phase']['size']==8 and out['phase']['flow']=='Zulegen'
    assert out['book'][ph.KEY]


def test_ui_filter_and_live_capture(store,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from types import SimpleNamespace
    rows=panel()
    items=ph.evaluate(rows,NOW)
    app=AppTest.from_string("""
import streamlit as st
from modules.phase_ui import panel
panel(st,st.session_state.items_eh,'test',expanded=True)
""",default_timeout=20)
    app.session_state.items_eh=items
    app.run()
    assert not app.exception and len(app.dataframe[0].value)==8
    app.radio(key='test_phase').set_value('Erholungsführer').run()
    assert not app.exception and len(app.dataframe[0].value)==4
    class Clock(pd.Timestamp):
        @classmethod
        def now(cls,*a,**kw):return NOW
    monkeypatch.setattr(op.pd,'Timestamp',Clock)
    scope=('Test','Charttechnik','Swing')
    op.capture(SimpleNamespace(warning=pytest.fail),store,scope,pd.DataFrame(rows))
    book=op.read(store,scope,True)[1]
    assert len(book[ph.KEY])==8
    assert ph.reference(store)['AAA']['phase']
