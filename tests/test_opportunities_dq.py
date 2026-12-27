from test_setup_alert_crv_evidence import setup_alerts
from copy import deepcopy
from types import SimpleNamespace
import json
import pandas as pd
import pytest
from modules import opportunities as op
from modules.live_screener_snapshot import dataframe_to_payload,dataframe_from_payload
from modules.storage.manager import StorageManager
from modules.storage.local_backend import LocalJsonBackend

NOW=pd.Timestamp('2026-11-06T23:00Z')
SCOPE=('Test','Charttechnik','Swing')


def sample(end='2026-11-06',ticker='HALO'):
    dates=[d.date().isoformat() for d in pd.bdate_range(end=end,periods=90)]
    bars=[dict(date=d,open=100.,high=101.,low=99.,close=100.) for d in dates]
    bars[-1].update(open=99.,low=98.,close=100.8)
    extra=dict(date=end,volumes=dict.fromkeys(dates,100.),index='SPY',bench={},
               fetched=end+'T22:00Z')
    extra['volumes'][end]=200.
    return {'Ticker':ticker,'Live-Score':'70/100','Ampel':'🔴',op.KEY:extra,
        '__chart_patterns':dict(policy=op.POLICY,available=True,basis_date=end,ticker=ticker,chart=bars)}


def empty():return dict(scores={},events={})


def kinds(r):
    return {s['kind']:s for s in op.detect(r['__chart_patterns']['chart'],r[op.KEY],50,70)[0]}


def test_trap_and_score_do_not_need_green_or_raise_without_evidence():
    r=sample()
    hits=kinds(r)
    assert hits['Bärenfalle']['short']==2 and 'Signalbeschleunigung' in hits
    r[op.KEY]['volumes']={}
    assert kinds(r)['Bärenfalle']['short']==1
    r['__chart_patterns']['chart'][-1].update(low=99.5,open=100.)
    assert 'Bärenfalle' not in kinds(r)


def test_relative_strength_requires_matching_sessions_and_rebound():
    r=sample()
    dates=list(r[op.KEY]['volumes'])[-16:]
    r[op.KEY]['bench']={d:100 if i%2==0 else 98 for i,d in enumerate(dates)}
    assert 'Relative Stärke' in kinds(r)
    del r[op.KEY]['bench'][dates[-3]]
    assert 'Relative Stärke' not in kinds(r)


def test_compression_distance_and_volume():
    r=sample()
    for b in r['__chart_patterns']['chart'][-5:]:
        b.update(high=100.9,low=100.4,close=100.7,open=100.5)
        r[op.KEY]['volumes'][b['date']]=60.
    assert kinds(r)['Ausbruchsvorbereitung']['short']==2
    r['__chart_patterns']['chart'][-8]['high']=112.
    assert 'Ausbruchsvorbereitung' not in kinds(r)


def test_first_pullback_rejects_repeated_bounce():
    r=sample()
    bars=r['__chart_patterns']['chart']
    for b,c in zip(bars[-5:],[104,103,102,101.5,102]):
        b.update(high=c+.3,low=c-.4,close=c,open=c-.1)
    r[op.KEY]['volumes'][bars[-5]['date']]=250.
    assert 'Erster Rücksetzer' in kinds(r)
    bars[-3].update(high=104.5,low=103.5,close=104.)
    assert 'Erster Rücksetzer' not in kinds(r)


@pytest.mark.parametrize('bad',['old','stale','missing','early','future','wrong'])
def test_freshness_guards(bad):
    r=sample()
    if bad=='old':r['__chart_patterns']['basis_date']='2026-11-05'
    if bad=='stale':r['__chart_patterns']['stale']=True
    if bad=='missing':del r[op.KEY]
    if bad=='early':r[op.KEY]['fetched']='2026-11-06T18:00Z'
    if bad=='future':r[op.KEY]['fetched']='2026-11-07T18:00Z'
    if bad=='wrong':r['Ticker']='OTHER'
    book=empty()
    op.record(book,[r],NOW)
    assert book==empty()


def test_first_signal_frozen_and_outcomes_only_after_close():
    r=sample()
    original=deepcopy(r)
    book=empty()
    book['scores']['HALO']={'2026-11-05':50}
    for _ in range(3):op.record(book,[r],NOW)
    assert len(book['events'])==2 and r==original
    assert all(not e['results'] for e in book['events'].values())
    later=sample('2026-11-11')
    data=later['__chart_patterns']['chart']
    data[-4]=r['__chart_patterns']['chart'][-1]
    for b in data[-3:]:b.update(open=101.,close=102.,high=103.,low=100.)
    op.record(book,[later],pd.Timestamp('2026-11-11T23:00Z'))
    e=next(iter(book['events'].values()))
    assert set(e['results'])=={'1','3'}
    summary,detail=op.report(book,3,10)
    assert summary[0]['Bestätigt']==1
    assert summary[0]['Median ab Eröffnung %']==pytest.approx((102/101-1)*100-.1)
    assert op.report(book,1,10)[0][0]['Ab Eröffnung messbar']==0
    assert detail[-1]['Nach Modellkosten %']==pytest.approx((102/100.8-1)*100-.1)
    assert op.report(book,5,10)[0][0]['Median ab Hinweis %'] is None
    json.dumps(book,allow_nan=False)


def test_no_backdating_or_counting_across_gap_or_repricing():
    r=sample()
    book=empty()
    op.record(book,[r],NOW)
    event=next(iter(book['events'].values()))
    bars=r['__chart_patterns']['chart']+[dict(date='2026-11-10',close=105.,low=100.)]
    op.follow(event,bars,'US')
    assert not event['results'] and 'Lücke' in event['error']
    bars[-2]['close']=95.
    op.follow(event,bars,'US')
    assert not event['results'] and 'Kursbasis' in event['error']


def test_storage_partial_and_snapshot(tmp_path,monkeypatch):
    storage=StorageManager(user_id='test',local_backend=LocalJsonBackend(tmp_path))
    df=dataframe_from_payload(dataframe_to_payload(pd.DataFrame([sample(),sample(ticker='ABC')])))
    original=op.record
    monkeypatch.setattr(op,'record',lambda b,r,n:original(b,r,NOW))
    op.capture(SimpleNamespace(warning=pytest.fail),storage,SCOPE,df,['ABC'])
    assert set(op.read(storage,SCOPE,True)[1]['scores'])=={'ABC'}
    assert not op.read(storage,('Other','Charttechnik','Swing'))[1]['events']


def test_streamlit_panel():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from test_opportunities_dq import *
from unittest.mock import patch
r=sample()
book=empty()
op.record(book,[r],NOW)
with patch.object(op,'read',return_value=('key',book)),patch.object(op,'validated',return_value=(r['__chart_patterns']['chart'],r[op.KEY])):
    op.render(st,None,SCOPE,pd.DataFrame([r]))
""").run(timeout=20)
    assert not app.exception and 'Bärenfalle' in app.dataframe[0].value.Setup.tolist()
    app.checkbox[-1].check().run()
    assert not app.exception and 'Tief ggü. Basis %' in app.dataframe[-1].value


def test_all_horizons_and_invalidation_before_confirmation():
    r=sample()
    book=empty()
    op.record(book,[r],NOW)
    e=next(iter(book['events'].values()))
    bars=r['__chart_patterns']['chart']
    for d in pd.bdate_range('2026-11-09','2026-12-15'):
        if op.bounds(d.date(),'US'):
            bars.append(dict(date=d.date().isoformat(),low=95.,close=97. if len(bars)==90 else 110.))
    op.follow(e,bars,'US')
    assert set(e['results'])=={'1','3','5','10','20'}
    assert e['results']['20']['status']=='Vorher verworfen'
    assert e['results']['20']['adverse']<0


def test_volume_and_index_from_existing_frames_only():
    r=sample()
    f=pd.DataFrame(r['__chart_patterns']['chart']).set_index('date')
    f.index=pd.to_datetime(f.index)
    f.columns=[k.title() for k in f]
    f['Volume']=100.
    f.loc[pd.Timestamp('2026-11-09')]=[999.]*5
    before=f.copy()
    p=dict(r['__chart_patterns'],market='US')
    data=op.evidence(dict(df=f,benchmark_symbol='SPY',_benchmark_dq=op.benchmark(f),
                     history_metadata={'fetched_at':'2026-11-06T22:00Z'}),p)
    assert max(data['volumes'])=='2026-11-06' and data['index']=='SPY'
    assert data['bench']['2026-11-06']==100.8
    pd.testing.assert_frame_equal(before,f)


def test_failed_selective_refresh_cannot_surface_prior_hit():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string("""
import streamlit as st
from test_opportunities_dq import *
from unittest.mock import patch
with patch.object(op,'read',return_value=('key',empty())),patch.object(op,'inspect_row',side_effect=AssertionError):
    op.render(st,None,SCOPE,pd.DataFrame([sample()]),pd.DataFrame([{'Ticker':'HALO'}]))
""").run(timeout=20)
    assert not app.exception and '0 Hinweise' in app.expander[0].label


def test_red_lamp_and_fresh_timing_in_real_monitor(monkeypatch,setup_alerts):
    from modules import live_monitor as lm
    from modules import support_map as sm
    from datetime import datetime
    scope=setup_alerts.__globals__
    for name in ['_v210_alert_price','_v210_alert_num']:
        monkeypatch.setattr(lm,name,scope[name],raising=False)
    monkeypatch.setattr(lm,'build_setup_alerts_v210',setup_alerts,raising=False)
    monkeypatch.setattr(lm,'get_current_berlin_time',lambda:datetime(2026,11,6,23),raising=False)
    monkeypatch.setattr(lm,'_v214_monitor_final_release_check',lambda *a:(False,[]),raising=False)
    monkeypatch.setattr(lm,'shorten_text',lambda v,n:str(v)[:n],raising=False)
    monkeypatch.setattr(lm,'_v232_is_current_baseline_source',lambda v:False,raising=False)
    monkeypatch.setattr(sm,'utc',lambda value=None:NOW)
    f=pd.DataFrame(sample()['__chart_patterns']['chart']).set_index('date')
    f.index=pd.to_datetime(f.index)
    f.columns=[k.title() for k in f]
    f['Volume']=100.
    r=dict(ticker='HALO',df=f,price=100.8,valid_trade_setup=False,trigger_status='Passiv',ma20=100.,
           history_metadata={'fetched_at':'2026-11-06T22:00Z'},benchmark_symbol='SPY',_benchmark_dq=op.benchmark(f))
    d=dict(bucket='Starke Watchlist',grade='B',score=80,crv=2,crv_entry=2,
           crv_now_eligible=False,crv_entry_eligible=False,entry_zone='99 - 101',wave_invalidation='90')
    row=lm._v212_monitor_status_from_decision(r,d)
    assert any(hit['kind']=='Bärenfalle' for hit in op.inspect_row(row,empty(),NOW)[2])
