from test_opportunities_dq import NOW, sample, StorageManager, LocalJsonBackend
from modules import single_opportunities as dy, chart_summary
from modules.chart_overlays import build_candlestick_chart
import pandas as pd
import socket


def stock():
    frame=pd.DataFrame(sample()['__chart_patterns']['chart']).set_index('date')
    frame.index=pd.to_datetime(frame.index)
    frame.columns=frame.columns.str.title()
    frame['Volume']=100.
    frame.iloc[-1,4]=200.
    frame.iloc[-15,1]=110.
    return dict(ticker='HALO',ccy='USD',df=frame,horizon_label='Swing',
                history_metadata={'fetched_at':'2026-11-06T22:00Z'})


def test_closed_chart_and_summary(monkeypatch):
    def offline(*a,**k):
        raise AssertionError('No network')
    monkeypatch.setattr(socket.socket,'connect',offline)
    r=stock()
    data=dy.prepare(r,72,None,now=NOW)
    assert not data['error'],data
    assert set(data['plans'])=={'Kurzfrist','Swing'}
    fig=build_candlestick_chart(r['df'],'HALO','USD')
    shown=dy.overlay(fig,data,'Beide')
    assert len(shown.data)==len(fig.data)+3
    assert {t.y[0] for t in shown.data[-3:]}=={98,101,110}
    assert all(t.yaxis=='y' and 'Kurzfrist + Swing' in t.name for t in shown.data[-3:])
    assert dy.overlay(fig,data,'Aus') is fig
    pkg=chart_summary.build_summary(r,now=NOW)
    assert 'über 101 USD' in dy.brief(data,pkg,'Swing')
    assert '101 USD' not in dy.brief(data,dict(pkg,stale=True),'Swing')


def test_capture_and_follow(tmp_path):
    store=StorageManager(user_id='test',local_backend=LocalJsonBackend(tmp_path))
    r=stock()
    assert not dy.prepare(r,70,store,now=NOW)['book']['events']
    first=dy.prepare(r,70,store,capture=True,now=NOW)['book']
    assert first['events'] and len(first[dy.live.KEY])==1
    assert dy.prepare(r,70,store,capture=True,now=NOW)['book']==first
    assert not dy.prepare(dict(r,horizon_label='Other'),70,store,now=NOW)['book']['events']
    later=pd.Timestamp('2026-11-09T23:00Z')
    assert dy.prepare(r,70,store,now=later,capture=True)['error']
    r['df'].loc[pd.Timestamp('2026-11-09')]=[101.,103.,100.,102.,100.]
    r['history_metadata']['fetched_at']='2026-11-09T22:00Z'
    second=dy.prepare(r,80,store,now=later,capture=True)
    assert not second['error']
    assert any('Sofort-Score' in hit['why'] for hit in second['hits'])
    assert second['book'][dy.live.KEY]['HALO|2026-11-06']['results']['1']>0
    for key in first['events']:
        assert second['book']['events'][key]['results']['1']['status']=='Bestätigt'


def test_unavailable_and_readonly():
    r=stock()
    r['history_metadata']={}
    data=dy.prepare(r,70,None,now=NOW)
    assert not data['plans'] and data['error'] and data['warning']


def test_streamlit(tmp_path):
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from test_single_opportunities_dy import *
from pathlib import Path
r=stock()
storage=StorageManager(user_id='demo',local_backend=LocalJsonBackend(Path(%r)))
data=dy.prepare(r,72,storage,now=NOW,capture=True)
dy.chart(st,build_candlestick_chart(r['df'],'HALO','USD'),data,'USD')
dy.render(st,data)
chart_summary.render_summary(st,r,now=NOW,experiment=data)
""" % str(tmp_path)).run(timeout=25)
    assert not app.exception
    app.radio[0].set_value('Swing').run()
    app.checkbox[0].check().run()
    assert not app.exception
    assert any('Sofort-Priorität' in w.label for w in app.radio)
    app.selectbox[-1].select('Swing').run()
    assert any('Experimentell · Swing' in w.value for w in app.markdown)


def test_swing_only_and_missing_target():
    r=stock()
    data=dy.prepare(r,70,None,now=NOW)
    del data['plans']['Kurzfrist']
    data['plans']['Swing']['target']=None
    fig=build_candlestick_chart(r['df'],'HALO','USD')
    assert len(dy.overlay(fig,data,'Kurzfrist').data)==len(fig.data)
    assert len(dy.overlay(fig,data,'Swing').data)==len(fig.data)+2
    assert 'Widerstand ist noch offen' in dy.brief(data,chart_summary.build_summary(r,now=NOW),'Swing')


def test_failed_storage_does_not_claim_recording(tmp_path,monkeypatch):
    store=StorageManager(user_id='test',local_backend=LocalJsonBackend(tmp_path))
    monkeypatch.setattr(store,'save_namespace',lambda *a:False)
    data=dy.prepare(stock(),70,store,now=NOW,capture=True)
    assert data['plans'] and data['warning'] and not data['book']['events']
