from copy import deepcopy
import json
import pandas as pd
import pytest
from modules import radar_weighting as w, radar_opportunities as dr, opportunities as op
from test_radar_opportunities_dr import store, scan, frame, book, NOW


def hit(i,short=1,swing=1,gap=1,target=105,floor=98):
    return dict(kind=op.NAMES[i],short=short,swing=swing,dist=gap,level=100+gap,
                target=target,floor=floor,why='Test',crv=None)


def row(t,*signals,score=50):
    return dict(ticker=t,light_score=score,signals=list(signals))


def test_order_and_duplicates():
    rows=[row('A',hit(1),hit(2),hit(3),hit(6)),
          row('B',hit(0),hit(1),hit(2)),
          row('C',hit(0,2),hit(1)),
          row('D',hit(1,2),hit(5,2),hit(9,2)),
          row('E',hit(0),hit(2)),
          row('F',hit(0)), row('G',score=99)]
    assert [r['ticker'] for r in sorted(rows[::-1],key=lambda r:dr.priority(r,'Kurzfrist'))]==list('ABCDEFG')
    assert [w.assess(r,'short')['tier'] for r in rows]==[5,4,3,2,1,1,0]
    assert min(rows,key=lambda r:dr.priority(r,'Klassisch'))['ticker']=='G'
    assert w.assess(rows[3],'short')['count']==1
    assert w.assess(row('Z',hit(7),hit(0),hit(4),hit(8),hit(3),hit(9)),'short')['count']==2


def test_horizon_and_ties():
    a=row('A',hit(1,2),hit(2,0),hit(3,0),hit(6,0))
    assert w.assess(a,'short')['tier']==2
    assert w.assess(a,'swing')['tier']==5
    def key(**kw):return w.key(row('A',hit(0,**kw)),'short')
    assert key(gap=.5)<key(gap=1)
    assert key(target=110)<key(target=103)<key(target=None)
    assert key(floor=99)<key(floor=95)
    assert key(target=107,floor=98)<key(target=105,floor=99)
    assert w.assess(row('B',hit(1,target=None)),'short')['rr'] is None


def synthetic(monkeypatch):
    original=op.inspect_row
    def inspect(row,book,now):
        bars,score,_,notes=original(row,book,now)
        signals=([hit(1,2,2,.1)] if row['Ticker']=='FAST' else
                 [hit(1,2,1),hit(6,1,0),hit(5,2,1)])
        return bars,score,signals,notes
    monkeypatch.setattr(op,'inspect_row',inspect)


def test_one_slot_pair_and_followup(store,monkeypatch):
    synthetic(monkeypatch)
    p=scan(store)
    assert p['signals_saved'] and p['preselected_symbols']==['HALO']
    hits,_=dr.tables(p,NOW,True)
    assert hits[0]['Priorität Kurzfrist']=='🟢 Erhöht · 2'
    assert hits[0]['Priorität Swing']=='🟡 Beobachten · 1'
    assert dr.tables(p,NOW,False)[0][0]['Priorität Kurzfrist']=='–'
    saved=deepcopy(book(store,p)['light_weight_dt'])
    assert len(saved)==2
    assert saved['HALO|2026-11-06']['short']==[3,2,False,True]
    assert saved['FAST|2026-11-06']['short']==[2,1,True,False]
    assert scan(store,'Swing')['preselected_symbols']==['FAST']
    assert scan(store,'Klassisch')['preselected_symbols']==['FAST']
    assert saved==book(store,p)['light_weight_dt']
    def later(t):
        f=frame(t)
        f.loc[pd.Timestamp('2026-11-09')]=[101.,103.,100.,102.,100.]
        f.attrs['chsm_history']['fetched_at']='2026-11-09T22:00Z'
        return f
    q=scan(store,loader=later,now=pd.Timestamp('2026-11-09T23:00Z'))
    result=book(store,q)
    grouped,models,details=w.report(result,'short',1,10)
    assert len(details)==4 and len(grouped)==2
    assert models[0]['Auswertbar']==models[1]['Auswertbar']==1
    assert models[3]['Median netto %']==pytest.approx(100*(102/100.8-1)-.1)
    assert models[2]['Median netto %']==pytest.approx(100*(102/119-1)-.1)
    assert w.report(result,'short',5,0)[1][1]['Median netto %'] is None
    json.dumps(result,allow_nan=False)


def test_old_book_and_unchecked(store):
    assert not w.report({},'short',5,10)[0]
    def missing(t):
        f=frame(t)
        f.attrs.clear()
        return f
    p=scan(store,loader=missing)
    assert not book(store,p)['light_weight_dt']


def test_ui_filter_no_provider(store):
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from test_radar_opportunities_dr import dr,NOW
from unittest.mock import patch
with patch.object(dr.op,'read',return_value=('key',st.session_state.book)):
    dr.render(st,None,st.session_state.payload,NOW,True)
""")
    p=scan(store)
    app.session_state['payload']=p
    app.session_state['book']=book(store,p)
    app.run(timeout=20)
    app.checkbox(key='dt_show').check().run()
    assert not app.exception and 'Vorauswahl' in app.dataframe[-1].value
    app.radio(key='dt_compare').set_value('Swing').run()
    app.checkbox(key='dt_details').check().run()
    assert not app.exception and len(app.dataframe[-1].value)==2


def test_full_horizons_and_no_repricing():
    data = pd.bdate_range('2026-10-05',periods=21)
    bars = [dict(date=d.date().isoformat(),close=100.+i) for i,d in enumerate(data)]
    e = dict(day=bars[0]['date'],close=100.,seen='2026-10-05T23:00Z',results={})
    op.follow(e,bars,'US',price_only=True)
    assert sorted(map(int,e['results']))==list(op.DAYS)
    for n in op.DAYS:
        assert e['results'][str(n)]==pytest.approx(n)
    e.update(results={},close=90.)
    op.follow(e,bars,'US',price_only=True)
    assert not e['results'] and 'error' in e
    e.update(close=100.)
    op.follow(e,bars[:1]+bars[2:],'US',price_only=True)
    assert not e['results'] and 'Lücke' in e['error']
