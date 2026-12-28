from test_single_opportunities_dy import stock, NOW, StorageManager, LocalJsonBackend, dy
from test_setup_alert_crv_evidence import setup_alerts
import pandas as pd
import pytest
from datetime import datetime
from modules import live_monitor as lm, shared_live_score as shared, opportunities as op
from modules import support_map as sm, risk_comparison as rc


@pytest.mark.parametrize('profile',[shared.SHORT,shared.SWING])
def test_score_from_actual_monitor_and_same_hits(setup_alerts,monkeypatch,profile,tmp_path):
    scope=setup_alerts.__globals__
    for name in ['_v210_alert_price','_v210_alert_num']:
        monkeypatch.setattr(lm,name,scope[name],raising=False)
    monkeypatch.setattr(lm,'build_setup_alerts_v210',setup_alerts,raising=False)
    monkeypatch.setattr(lm,'get_current_berlin_time',lambda:datetime(2026,11,6,23),raising=False)
    monkeypatch.setattr(lm,'_v214_monitor_final_release_check',lambda *a:(False,[]),raising=False)
    monkeypatch.setattr(lm,'shorten_text',lambda v,n:str(v)[:n],raising=False)
    monkeypatch.setattr(lm,'_v232_is_current_baseline_source',lambda v:False,raising=False)
    monkeypatch.setattr(sm,'utc',lambda value=None:NOW)
    r=dict(stock(),price=100.8,valid_trade_setup=False,trigger_status='Passiv',ma20=100.,benchmark_symbol='SPY')
    r['_benchmark_dq']=op.benchmark(r['df'])
    d=dict(bucket='Starke Watchlist',grade='B',score=80,crv=2,crv_entry=2,
           crv_now_eligible=False,crv_entry_eligible=False,entry_zone='99 - 101',wave_invalidation='90')
    def decide(r,style):
        assert style=='Charttechnik'
        return d
    monkeypatch.setattr(lm,'build_professional_radar_decision_v18',decide,raising=False)
    monkeypatch.setattr(lm,'_CONTEXT',{})
    row=lm._v212_monitor_status_from_decision(r,d,'Charttechnik',live_horizon=profile)
    def forbidden(*args,**kwargs):
        pytest.fail('provider or full analysis invoked')
    monkeypatch.setattr(lm,'_CONTEXT',dict(load_benchmark_data=forbidden,package_scan_fields=forbidden,
                                          analyze_stock_live_cached_v2414=forbidden))
    score=shared.local_score(r,profile)
    assert row['Live-Score']==f'{score}/100'
    shared.local_score(dict(r,ticker='SAP.DE'),profile)
    storage=StorageManager(user_id='one',local_backend=LocalJsonBackend(tmp_path))
    actual=dy.prepare(r,None,storage,now=NOW,live_horizon=profile,capture=True)
    assert actual['score']==score and not actual['warning']
    assert actual['hits']==op.inspect_row(row,{'scores':{}},NOW)[2]
    assert actual['plans']==rc.evaluate(row,{'scores':{}},NOW)['plans']


def test_shared_reference_isolated_by_profile_user_and_data(tmp_path):
    storage=StorageManager(user_id='one',local_backend=LocalJsonBackend(tmp_path))
    other=StorageManager(user_id='two',local_backend=LocalJsonBackend(tmp_path))
    r=stock()
    p=dy.build_chart_patterns(r,now=NOW)
    row={'Ticker':'HALO','Live-Score':'61/100','__chart_patterns':p,op.KEY:op.evidence(r,p)}
    shared.reference(storage,shared.SHORT,[row],NOW,capture=True)
    same=dy.prepare(r,12,storage,now=NOW,capture=True)
    assert same['score']==61 and 'Screener' in same['source']
    assert dy.prepare(r,12,other,now=NOW)['score']==12
    assert dy.prepare(r,12,storage,now=NOW,live_horizon=shared.SWING)['score']==12
    r['df'].iloc[-1,4]=300.
    assert dy.prepare(r,12,storage,now=NOW)['score']==12
    r['df'].loc[pd.Timestamp('2026-11-09')]=[101.,103.,100.,102.,100.]
    r['history_metadata']['fetched_at']='2026-11-09T22:00Z'
    now=pd.Timestamp('2026-11-09T23:00Z')
    later=dy.prepare(r,70,storage,now=now)
    assert any('Live-Score 61 → 70' in hit['why'] for hit in later['hits'])
    p=dy.build_chart_patterns(r,now=now)
    row={'Ticker':'HALO','Live-Score':'70/100','__chart_patterns':p,op.KEY:op.evidence(r,p)}
    history=shared.attach(None,storage,('other list','Charttechnik',shared.SHORT),{'scores':{}},[row])
    assert op.inspect_row(row,history,now)[2]==later['hits']
    assert rc.evaluate(row,history,now)['priorities']==later['priorities']


def test_old_scores_never_used_for_new_acceleration(tmp_path):
    storage=StorageManager(user_id='one',local_backend=LocalJsonBackend(tmp_path))
    r=stock()
    p=dy.build_chart_patterns(r,now=NOW)
    key,old=op.read(storage,('single-dy','HALO','Swing','Ausgewogen'))
    row={'Ticker':'HALO','Sofort-Score':10,'__chart_patterns':p,op.KEY:op.evidence(r,p)}
    op.record(old,[row],NOW)
    assert storage.save_namespace(key,old)
    r['df'].loc[pd.Timestamp('2026-11-09')]=[101.,103.,100.,102.,100.]
    r['history_metadata']['fetched_at']='2026-11-09T22:00Z'
    data=dy.prepare(r,80,storage,now=pd.Timestamp('2026-11-09T23:00Z'),capture=True)
    assert not any(hit['kind']==op.NAMES[0] for hit in data['hits'])
    assert data['archive']['scores']==old['scores']
    assert all('1' in x['results'] for x in data['archive']['events'].values())
