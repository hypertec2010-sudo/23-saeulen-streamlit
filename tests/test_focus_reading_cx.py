from copy import deepcopy
import json
from pathlib import Path
import pandas as pd
import pytest
from modules.focus_reading import interpret_focus,reading_brief,attach_focus_readings
from modules.focus_zone_ui import render_focus_zones
from modules.live_screener_snapshot import dataframe_to_payload,dataframe_from_payload


def package(price=102,prev=103,low=99,high=100,bar_low=None,open_=None,date='2026-11-04'):
    zone=dict(low=low,high=high,count=2,families=['S/R','Fibonacci'],distance_pct=(high/price-1)*100,
              role='Unterstützungsbereich',action='prüfen',evidence=[dict(family='S/R',price=low,label='Support',date=date),
              dict(family='Fibonacci',price=high,label='Fib',date=date)])
    return dict(policy='focus_zones_v30.21cw',available=True,stale=False,basis_date='2026-11-06',currency='USD',
                price=price,atr=2.,zones=[zone],references=[dict(price=110.,label='Widerstand',family='S/R',date=date)],
                reason='Kein eigenständiges Signal.',chart=[dict(date='2026-11-05',open=prev,high=prev+1,low=prev-1,close=prev),
                dict(date='2026-11-06',open=open_ if open_ is not None else price+.5,high=price+1,
                     low=bar_low if bar_low is not None else price-.5,close=price)])


@pytest.mark.parametrize('p,state',[
    (package(price=101,prev=103),'support'),
    (package(price=101,prev=100,bar_low=99.5,open_=100),'reaction'),
    (package(price=98,prev=98),'resistance'),
    (package(price=99.5,prev=100),'inside'),
    (package(price=98,prev=100),'broken'),
    (package(price=120,prev=121),'far'),
])
def test_states_have_concrete_distinct_entry_and_position_readings(p,state):
    before=deepcopy(p);r=interpret_focus(p)
    assert r['state']==state
    assert all(r[key] for key in ('headline','interesting','against','entry','position'))
    assert 'USD' in r['interesting']
    assert r['entry']!=r['position']
    if state=='far':
        assert not r['invalid'] and r['confirmation'] is None
    else:
        assert 'USD' in r['invalid'] and r['confirmation']>p['zones'][0]['high']
    assert p==before
    json.dumps(r,allow_nan=False)


def test_today_derived_zone_does_not_claim_a_historical_break():
    p=package(price=98,prev=100,date='2026-11-06')
    assert interpret_focus(p)['state']=='resistance'
    p['zones'][0]['evidence'][0]['date']=''
    assert interpret_focus(p)['state']=='resistance'


def test_stale_and_missing_basis_never_suggest_current_confirmation():
    p=package(price=101,prev=100,bar_low=99.5,open_=100);p['stale']=True
    r=interpret_focus(p)
    assert r['state']=='stale' and r['confirmation'] is None and r['zone'] is None
    p=package();p['chart']=p['chart'][:1]
    assert interpret_focus(p)['state']=='unavailable'
    assert interpret_focus(None)['state']=='unavailable'
    p=package();p['zones']=[]
    assert interpret_focus(p)['state']=='no_zone'


def test_counter_distance_is_not_rr_and_does_not_invent_a_target():
    p=package(price=98,prev=98);r=interpret_focus(p)
    assert r['space_now_pct']==pytest.approx((99/98-1)*100)
    assert r['space_after_confirmation_pct']==pytest.approx((110/r['confirmation']-1)*100)
    assert r['counter']['price']==110
    assert not any(key in r for key in ('crv','target','stop','win_probability','buy'))
    p['references']=[];r=interpret_focus(p)
    assert r['counter'] is None and r['space_after_confirmation_pct'] is None
    assert 'unbekannt' in r['against']


def test_nearest_counter_uses_full_references_outside_selected_zone():
    p=package();p['references'] += [dict(price=105,label='Nähere Gegenmarke'),dict(price=99.5,label='Innerhalb Band')]
    assert interpret_focus(p)['counter']['price']==105
    p=package(price=99.5,prev=100);p['references']=[dict(price=100.1,label='Knapp über dem Band')]
    r=interpret_focus(p)
    assert r['space_after_confirmation_pct']<0 and 'Geringer Spielraum' in r['against']


def test_unconfirmed_resistance_has_conditional_invalidation():
    r=interpret_focus(package(price=98,prev=98))
    assert 'Erst nach bestätigter Rückeroberung' in r['invalid']
    assert 'bereits nicht bestätigt' in interpret_focus(package(price=98,prev=100))['invalid']


def test_saved_and_old_snapshots_get_readings_without_provider_calls():
    p=package();frame=pd.DataFrame([{'Ticker':'HALO','__focus_zones':p},{'Ticker':'OLD'}]);before=frame.copy(deep=True)
    out=attach_focus_readings(frame)
    assert 'Fokus-Lesart' not in frame and out.iloc[0]['Fokus-Lesart']==reading_brief(p)
    assert 'neu prüfen' in out.iloc[1]['Fokus-Lesart']
    restored=dataframe_from_payload(json.loads(json.dumps(dataframe_to_payload(out))))
    assert restored.iloc[0]['__focus_zones']==p
    assert restored.iloc[0]['Fokus-Lesart']==reading_brief(p)
    pd.testing.assert_frame_equal(before,frame)


@pytest.mark.parametrize('mode',['Möglicher Einstieg','Bestehende Position'])
def test_ui_puts_plain_language_before_chart_and_keeps_two_user_views(mode):
    class UI:
        def __init__(self):self.events=[]
        def expander(self,*args,**kwargs):return self
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def radio(self,*args,**kwargs):return mode
        def caption(self,text):self.events.append(('caption',text))
        def warning(self,text):self.events.append(('warning',text))
        def info(self,text):self.events.append(('info',text))
        def markdown(self,text):self.events.append(('markdown',text))
        def write(self,text):self.events.append(('write',text))
        def dataframe(self,*args,**kwargs):self.events.append(('table',None))
        def plotly_chart(self,*args,**kwargs):self.events.append(('chart',None))
    p=package();ui=UI();render_focus_zones(ui,p);r=interpret_focus(p)
    expected=r['entry'] if mode=='Möglicher Einstieg' else r['position']
    assert ('write',expected) in ui.events
    assert ui.events.index(('write',r['interesting']))<ui.events.index(('chart',None))


def test_existing_enrichment_and_mobile_and_overview_are_integrated():
    root=Path(__file__).parents[1]
    monitor=(root/'modules/live_monitor.py').read_text()
    assert 'enriched = attach_focus_readings(enriched)' in monitor
    source=(root/'legacy_app.py').read_text()
    assert '"Fokus-Zone", "Fokus-Lesart", "Volatilität"' in source
    assert '_focus_reading_cx = html.escape' in source and '{_focus_reading_cx}</div>' in source


def test_invalid_or_stringified_snapshot_fields_are_handled_explicitly():
    p=package();p['zones'][0]['low']='99';p['zones'][0]['high']='100'
    assert interpret_focus(p)['state']=='support'
    p['chart'][-1]['low']=None
    assert interpret_focus(p)['state']=='unavailable'
    p=package();p['chart'][-1]['close']=1
    assert interpret_focus(p)['state']=='unavailable'
