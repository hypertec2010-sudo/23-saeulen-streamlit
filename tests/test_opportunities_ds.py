from copy import deepcopy
import json
import pandas as pd
import pytest
from modules import opportunities as op
from test_opportunities_dq import sample, empty, NOW
from test_radar_opportunities_dr import store, scan, frame, book

CAP, ACC, DIV, VCP, COMBO = op.ds.EXTRA


def fixture(kind):
    row=sample()
    b=row['__chart_patterns']['chart']
    v=row[op.KEY]['volumes']
    b[-1].update(open=100.,high=101.,low=99.,close=100.)
    v[b[-1]['date']]=100.
    if kind==CAP:
        b[-2].update(open=98.,high=99.,low=90.,close=91.)
        v[b[-2]['date']]=210.
        b[-1].update(open=92.,high=97.,low=91.,close=96.)
    if kind in (ACC,COMBO):
        for i in (-9,-6,-3,-1):
            b[i].update(close=100.9)
            v[b[i]['date']]=160.
    if kind==COMBO:
        b[-6]['close']=100.7
        b[-1].update(open=99.,low=98.)
        row[op.KEY]['bench']={d:100 if i%2==0 else 98 for i,d in enumerate(v)}
    if kind==DIV:
        for i,x in enumerate([99,98,97,96,95,94,93,92,91,90,92,94,96,95,94,93,92,91,89,90,91],-21):
            b[i].update(open=x,close=x,low=x-1,high=x+1)
    if kind==VCP:
        for i in range(-15,0):
            low=[93.,97.,99.][(i+15)//5]
            b[i].update(open=100.,close=100.7,low=low,high=101.)
            if i>=-5:v[b[i]['date']]=60.
        b[-1].update(close=100.9)
    return row


def hits(row):
    return {h['kind']:h for h in op.inspect_row(row,empty(),NOW)[2]}


@pytest.mark.parametrize('kind',op.ds.EXTRA)
def test_live_radar_and_book(store,kind):
    row=fixture(kind)
    hit=hits(row)[kind]
    assert hit['floor']<row['__chart_patterns']['chart'][-1]['close']<=hit['level']
    live=empty()
    for _ in range(2):op.record(live,[row],NOW)
    assert len([e for e in live['events'].values() if e['kind']==kind])==1
    assert kind in [r['Setup'] for r in op.report(live,5,10)[0]]
    def loader(t):
        if t=='FAST':return frame(t)
        f=pd.DataFrame(row['__chart_patterns']['chart']).set_index('date')
        f['volume']=pd.Series(row[op.KEY]['volumes'])
        f.columns=f.columns.str.title()
        f.index=pd.to_datetime(f.index)
        f.attrs=frame(t).attrs
        return f
    def cached(t):
        if kind!=COMBO:return '',None
        ref=pd.DataFrame({'Close':row[op.KEY]['bench']})
        ref.index=pd.to_datetime(ref.index)
        ref.attrs=frame(t).attrs
        return 'SPY',ref
    p=scan(store,'Swing',loader,cached_index=cached)
    assert p['preselected_symbols']==['HALO']
    radar={h['kind']:h for h in p['preselection'][0]['signals']}
    assert radar[kind]==hit
    assert kind in [e['kind'] for e in book(store,p)['events'].values()]
    json.dumps(live,allow_nan=False)


@pytest.mark.parametrize('kind',[CAP,ACC])
def test_volume_is_required(kind):
    r=fixture(kind)
    r[op.KEY]['volumes']={}
    assert kind not in hits(r)


def test_no_bounce_or_broken_low():
    r=fixture(CAP)
    r['__chart_patterns']['chart'][-1]['low']=89.
    assert CAP not in hits(r)
    r=fixture(CAP)
    r['__chart_patterns']['chart'][-1]['close']=93.
    assert CAP not in hits(r)


def test_pivot_and_momentum_required():
    r=fixture(DIV)
    r['__chart_patterns']['chart'][-1]['low']=87.
    assert DIV not in hits(r)
    r=fixture(DIV)
    r['__chart_patterns']['chart'][-3]['low']=89.5
    r['__chart_patterns']['chart'][-3].update(open=90.,close=90.)
    assert DIV not in hits(r)
    assert op.ds.wilder_rsi([100.]*60)[-1]==50.


def test_vcp_does_not_require_volume_or_accept_expansion():
    r=fixture(VCP)
    r[op.KEY]['volumes']={}
    assert hits(r)[VCP]['short']==1
    r['__chart_patterns']['chart'][-3]['low']=96.
    assert VCP not in hits(r)


def test_no_duplicate_families_or_mixed_horizons():
    signals=[dict(kind=k,level=101.,floor=98.,short=2,swing=1,dist=.5)
             for k in ('Bärenfalle',CAP,'Ausbruchsvorbereitung',VCP)]
    def forbidden(*args):pytest.fail('related rules counted twice')
    op.ds.combine(signals,op.NAMES,forbidden)
    signals[0]['swing']=signals[1]['swing']=0
    signals.append(dict(kind=ACC,level=102.,floor=99.,short=0,swing=1,dist=2.))
    op.ds.combine(signals,op.NAMES,forbidden)


def test_combo_outcome_after_one_session():
    r=fixture(COMBO)
    b=empty()
    op.record(b,[r],NOW)
    t=sample('2026-11-09')
    t['__chart_patterns']['chart'][-2]=deepcopy(r['__chart_patterns']['chart'][-1])
    t['__chart_patterns']['chart'][-1].update(open=101.,high=103.,low=100.,close=102.)
    op.record(b,[t],pd.Timestamp('2026-11-09T23:00Z'))
    grouped,detail=op.report(b,1,10)
    event=next(e for e in detail if e['Setup']==COMBO)
    assert ACC in event['Kombination'] and event['Status']=='Bestätigt'
    assert next(g for g in grouped if g['Setup']==COMBO)['Auswertbar']==1
    assert op.summarize(detail,'Kombination',[event['Kombination']])[0]['Bestätigt']==1


def test_flat_five_days_no_third_signal():
    r=fixture(COMBO)
    r['__chart_patterns']['chart'][-6]['close']=100.9
    assert set(hits(r))=={ACC,'Bärenfalle'}


def test_combo_without_benchmark_from_volume_reversal_and_score():
    r=fixture(COMBO)
    r[op.KEY]['bench']={}
    r['__chart_patterns']['chart'][-6]['close']=100.
    b=empty()
    b['scores']['HALO']={'2026-11-05':55}
    h={x['kind']:x for x in op.inspect_row(r,b,NOW)[2]}
    assert set(h[COMBO]['components'])=={'Signalbeschleunigung','Bärenfalle',ACC}


def test_live_combination_screen():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from test_opportunities_ds import *
from unittest.mock import patch
r=fixture(COMBO)
b=empty()
op.record(b,[r],NOW)
with patch.object(op,'read',return_value=('key',b)),patch.object(op,'validated',return_value=(r['__chart_patterns']['chart'],r[op.KEY])):
    op.render(st,None,('Test',),pd.DataFrame([r]))
""").run(timeout=20)
    assert not app.exception
    assert COMBO in app.dataframe[0].value.Setup.tolist()
    assert ACC in app.dataframe[-1].value.Kombination.tolist()[0]
