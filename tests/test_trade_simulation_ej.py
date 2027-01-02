from copy import deepcopy
import json
import socket
import pandas as pd
import pytest
from modules import trade_simulation as sim, phase_history as hist, phase_one, opportunities as op
from test_opportunities_dq import sample,NOW
from test_radar_opportunities_dr import store,scan
from modules.radar_scores import identity

def event(*bars,target=115):
    path=[[str(i+1),*b] for i,b in enumerate(bars)]
    path.extend([str(i+1),101,102,100,101] for i in range(len(path),25))
    return dict(day='2026-01-02',ticker='ABC',market='US',stage='base',path=path,atr=2,
                plans={'Kurzfrist':dict(entry=100,stop=90,target=target,signals=['Test'])})

def replay(e,entry=0,stop=0,exit=0,days=3,**kw):
    return sim.simulate(e,'Kurzfrist',sim.ENTRIES[entry],sim.STOPS[stop],sim.EXITS[exit],days,
                        **dict(dict(fee=0,spread=0,slip=0,multiple=2),**kw))

def test_open_and_plan_versus_filled_rr():
    r=replay(event((105,116,100,112)))
    assert r['Kauf']==105 and r['Verkauf']==115 and r['Plan-CRV']==1.5
    assert r['CRV bei Kauf']==pytest.approx(2/3)
    assert r['Netto R']==pytest.approx(2/3)
    assert r['Netto %']==pytest.approx(100*10/105)

@pytest.mark.parametrize('bar,price,why',[
    ((85,118,84,95),85,'Stop zur Eröffnung'),
    ((120,125,86,92),120,'Ziel zur Eröffnung'),
    ((100,118,89,104),90,'Stop zuerst · Reihenfolge offen')])
def test_gaps_and_double_hit(bar,price,why):
    r=replay(event((100,104,96,102),bar))
    assert r['Verkauf']==price and r['Status']==why

def test_breakout_next_open_and_retest_order():
    e=event((99,103,96,99),(99,108,98,105),(106,117,99,106),(105,116,102,113))
    assert replay(e,1)['Kaufdatum']=='3' and replay(e,1)['Kauf']==106
    r=replay(e,2)
    assert r['Kauf']==100 and r['Verkaufsdatum']=='4'
    assert replay(event((99,117,98,105)),1)['Status']=='Ziel vor Einstieg erreicht'
    assert replay(event((99,103,88,89)),1)['Status']=='Struktur vor Einstieg gebrochen'
    assert replay(event(*[(99,102,98,99)]*5),1)['Status']=='Keine Bestätigung'
    assert replay(event(*[(104,105,101,103)]*6),2)['Status']=='Kein Rücktest'

def test_atr_trails_only_next_day_and_time():
    e=event((100,113,97,111),(106,114,100,108))
    r=replay(e,stop=1,exit=1)
    assert r['Startstop']==96 and r['Letzter Stop']==107 and r['Verkauf']==106
    assert r['Verkaufsdatum']=='2'
    assert replay(e,exit=2)['Haltedauer']==3
    assert replay(e,exit=2,days=20)['Haltedauer']==20
    assert len(list(sim.compare([e],'Kurzfrist',3)))==18

def test_fees_spread_slippage_and_missing_target():
    e=event((100,110,95,101),target=None)
    assert not replay(e)['reif']
    r=replay(e,exit=2,fee=5,spread=6,slip=2)
    assert r['Kauf']==pytest.approx(100.05)
    assert r['Netto %']==pytest.approx(100*(1.01*(.9995/1.0005)**2-1))
    assert r['reif'] and list(sim.gates([r]))[0]['Signale']==0

def test_gates_keep_same_denominator_without_rounding():
    good=replay(event((100,116,99,110)))
    bad=replay(event((100,111,85,90),target=114.9999))
    pending=event((100,116,99,110))
    pending['path']=pending['path'][:2]
    off=replay(pending)
    assert not off['reif'] and off['Netto %']==15
    a,_,b,_,sub=sim.gates([good,bad,off])
    assert (a['Trades'],b['Trades'],sub['Trades'])==(2,1,1)
    assert a['Je Ausgangssignal %']==2.5 and b['Je Ausgangssignal %']==7.5
    assert a['Profitfaktor']==1.5 and b['Profitfaktor'] is None

def test_capture_and_dedup_without_network(monkeypatch):
    def offline(*a,**k):raise AssertionError('external call')
    monkeypatch.setattr(socket.socket,'connect',offline)
    r=sample()
    b=dict(scores={},events={})
    op.record(b,[r],NOW)
    def capture(now):
        hist.capture(b,[r],phase_one.evaluate([r],now),now)
    capture(NOW)
    e=next(iter(b[sim.KEY].values()))
    first=deepcopy(e)
    capture(NOW)
    assert len(b[sim.KEY])==1 and e==first
    bars=r['__chart_patterns']['chart']
    day='2026-11-09'
    bars.append(dict(date=day,open=101,high=102,low=96,close=99))
    r['__chart_patterns']['basis_date']=day
    r[op.KEY].update(date=day,fetched=day+'T22:00Z')
    capture(pd.Timestamp(day+'T23:00Z'))
    assert e['path']==[[day,101,102,96,99]]
    sim.advance(e,bars[:-2]+[dict(bars[-2],close=88),bars[-1]],89)
    assert 'error' in e
    sim.advance(e,bars,89)
    assert not e.get('error')
    e['seen']=day+'T15:00Z'
    sim.advance(e,bars,89)
    assert 'verstrichen' in e['error']
    e['seen']=first['seen']
    sim.advance(e,bars[:-1]+[dict(bars[-1],date='2026-11-10')],89)
    assert 'Handelstag' in e['error']
    json.dumps(b,allow_nan=False)

def test_radar_records_both_stages(store):
    p=scan(store)
    book=op.read(store,identity(p),True)[1]
    assert {e['stage'] for e in book[sim.KEY].values()}=={'base','full'}

def test_streamlit():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from modules.simulation_ui import render
render(st,st.session_state.b,'test')
""",default_timeout=20)
    app.session_state.b={sim.KEY:{'a':event()}}
    app.run()
    app.toggle[0].set_value(True).run()
    for switch in app.toggle:
        switch.set_value(True)
    app.run()
    assert not app.exception and [len(d.value) for d in app.dataframe]==[5,18,1]


def test_matched_strategy_delta_and_no_change_to_rules():
    events=[event((100,116,99,110)),event((100,111,85,90),target=114)]
    before=deepcopy(events)
    first=next(sim.compare(events,'Kurzfrist',3,fee=0,spread=0,slip=0))
    assert first['Effekt 1,5R (PP)']==pytest.approx(5)
    assert events==before


def test_old_events_use_signal_day_atr_not_following_candles():
    r=sample()
    book=dict(scores={},events={})
    op.record(book,[r],NOW)
    x=phase_one.read_row(r,NOW)
    sim.capture(book,{'HALO':x},{})
    atr=next(iter(book[sim.KEY].values()))['atr']
    del book[sim.KEY]
    x['bars'].append(dict(date='2026-11-09',open=101,high=200,low=51,close=140))
    x['day']='2026-11-09'
    sim.capture(book,{'HALO':x},{})
    e=next(iter(book[sim.KEY].values()))
    assert e['atr']==atr and len(e['path'])==1
