from copy import deepcopy
from types import SimpleNamespace
import pandas as pd
import pytest
from modules import pie_valuation as pv
from modules import pie_units as pu
from modules.quote_metadata import attach,from_loaded_ticker,KEY
from modules.provider_manager import YahooProvider,MarketDataProvider
from modules.live_screener_snapshot import dataframe_to_payload,dataframe_from_payload

NOW='2026-12-14T17:05:00Z'
DATE='2026-12-11'


def history():
    return pd.DataFrame({'Close':[100.,102.]},index=pd.to_datetime(['2026-12-10',DATE]))


def raw(ticker='HALO',currency='USD'):
    return dict(ticker=ticker,df=attach(history(),{'currency':currency,'symbol':ticker},ticker),
                info={},ccy='GBP',history_metadata={'fetched_at':NOW})


def old_row(ticker='HALO',currency='USD'):
    return dict(Ticker=ticker,__pie_quote={'policy':pv.POLICY,'ticker':ticker,'available':False,
        'reason':'Native Kurswährung/Kurseinheit fehlt oder wird nicht unterstützt.'},
        __chart_patterns={'policy':'chart_patterns_v30.21cm','ticker':ticker,'available':True,'stale':False,
            'currency':currency,'basis_date':DATE,'chart':[{'date':DATE,'close':100.}]},
        **{'Kursdaten-Abruf':NOW})


def holdings(ticker='HALO'):
    return [{'Ticker':ticker,'Gruppe':'Technology','Stückzahl':1.23456789}]


def test_history_native_currency_works_when_info_endpoint_has_no_currency():
    q=pv.build_quote(raw(),now=NOW)
    assert q['available'] and q['raw_currency']=='USD' and q['price']==102.
    assert q['unit_source']=='Yahoo-Chartantwort'


@pytest.mark.parametrize('currency,scale',[('GBP',1.),('GBp',.01),('GBX',.01),('EUR',1.)])
def test_history_currency_preserves_case_and_pence_units(currency,scale):
    q=pv.build_quote(raw('SHEL.L',currency),now='2026-12-14T15:00Z')
    assert q['available'] and q['raw_currency']==currency and q['unit_scale']==scale


def test_conflicting_native_units_block_instead_of_trusting_display_currency():
    r=raw('SHEL.L','GBp');r['info']={'currency':'GBP'}
    q=pv.build_quote(r,now='2026-12-14T15:00Z')
    assert not q['available'] and 'Widersprüchliche' in q['reason']
    r['info']['currency']='GBX'
    assert pv.build_quote(r,now='2026-12-14T15:00Z')['available']


def test_foreign_symbol_metadata_cannot_supply_native_units():
    r=raw();r['df'].attrs[KEY]['symbol']='OTHER'
    assert not pv.build_quote(r,now=NOW)['available']


def test_reading_loaded_metadata_never_calls_lazy_network_properties():
    class Ticker:
        def __init__(self):self._price_history=SimpleNamespace(_history_metadata={'symbol':'HALO','currency':'USD'})
        @property
        def history_metadata(self):raise AssertionError('No lazy property')
        def get_history_metadata(self):raise AssertionError('No request')
    frame=from_loaded_ticker(history(),Ticker(),'HALO')
    assert frame.attrs[KEY]['currency']=='USD'


def test_yahoo_history_preserves_same_response_metadata_in_one_call(monkeypatch):
    calls=[]
    class Ticker:
        _price_history=SimpleNamespace(_history_metadata={'symbol':'HALO','currency':'USD'})
        def __init__(self):self._price_history=self._price_history
        def history(self,**kwargs):calls.append(kwargs);return history()
    provider=object.__new__(YahooProvider);monkeypatch.setattr(provider,'ticker',lambda symbol:Ticker())
    frame=provider.history('HALO',period='3y',interval='1d')
    assert len(calls)==1 and frame.attrs[KEY]['currency']=='USD'
    cleaned=MarketDataProvider._clean_history_frame(frame)
    assert cleaned.attrs[KEY]==frame.attrs[KEY]


def test_missing_or_unrecognized_yfinance_internal_metadata_is_not_fabricated():
    assert KEY not in from_loaded_ticker(history(),SimpleNamespace(),'HALO').attrs
    assert KEY not in attach(history(),{'currency':'USD','symbol':'OTHER'},'HALO').attrs


def test_existing_snapshot_requires_explicit_units_and_does_not_infer_london_pence():
    frame=pd.DataFrame([old_row(),old_row('SHEL.L','GBP')]);h=holdings()+holdings('SHEL.L')
    table=pu.candidates(h,frame)
    assert list(table['Kurseinheit'])==['USD','']
    with pytest.raises(ValueError):pu.validate(table)
    assert not pv.value(holdings(),frame,currency='USD',now=NOW)['ok']


def test_confirmed_units_recover_existing_closed_prices_without_provider_or_mutation():
    frame=pd.DataFrame([old_row()]);before=deepcopy(frame.to_dict('records'))
    rebuilt=pu.apply(frame,{'HALO':'USD'})
    assert frame.to_dict('records')==before
    result=pv.value(holdings(),rebuilt,currency='USD',now=NOW)
    assert result['ok'] and result['total']==pytest.approx(123.456789)
    assert 'Nutzer' in result['rows'][0]['Einheit-Beleg']
    restored=dataframe_from_payload(dataframe_to_payload(rebuilt))
    assert pv.value(holdings(),restored,currency='USD',now=NOW)['ok']


def test_confirmation_never_replaces_valid_provider_units_or_recovers_other_bad_evidence():
    q=pv.build_quote(raw(),now=NOW);r=old_row();r['__pie_quote']=q
    frame=pu.apply(pd.DataFrame([r]),{'HALO':'EUR'})
    assert frame.iloc[0]['__pie_quote']['raw_currency']=='USD'
    r=old_row();r['__pie_quote']['reason']='Historie enthält zukünftige Tageskurse.'
    assert not pu.apply(pd.DataFrame([r]),{'HALO':'USD'}).iloc[0]['__pie_quote']['available']


def test_confirmation_keeps_stale_marks_and_missing_scan_symbols_blocked():
    r=old_row();r['__chart_patterns']['stale']=True
    assert not pu.apply(pd.DataFrame([r]),{'HALO':'USD'}).iloc[0]['__pie_quote']['available']
    rebuilt=pu.apply(pd.DataFrame([old_row()]),{'HALO':'USD','MISSING':'USD'})
    marked=pv.value(holdings()+holdings('MISSING'),rebuilt,currency='USD',now=NOW)
    assert not marked['ok'] and marked['total'] is None
    assert len(marked['rows'])==2 and marked['rows'][0]['Istwert USD']>0


def test_actual_unit_confirmation_ui_preserves_holdings_and_saved_units(tmp_path):
    from streamlit.testing.v1 import AppTest
    script='''import streamlit as st
import pandas as pd
from copy import deepcopy
from hashlib import sha256
from modules.pie_planner_ui import render
from modules.storage.manager import StorageManager
from modules.storage.local_backend import LocalJsonBackend
from modules import pie_planner as pp
key='pie_dc_'+sha256(b'owner|Mein Pie').hexdigest()[:16]
st.session_state.setdefault(key,{'owner':'owner','history':{},'reviews':[],
 'config':{'holdings':[{'Ticker':'HALO','Gruppe':'Technology','Stückzahl':1.23456789}],
           'cash':100.,'currency':'USD'}})
storage=StorageManager(user_id='owner',local_backend=LocalJsonBackend(PATH))
from modules.chart_markets import completed_day
row=ROW
now=pd.Timestamp.now(tz='UTC');day=completed_day(now,'US').isoformat()
row['__chart_patterns']['basis_date']=day
row['__chart_patterns']['chart'][-1]['date']=day
row['Kursdaten-Abruf']=now.isoformat()
render(st,pd.DataFrame([row]),storage=storage,watchlist='Example')
'''.replace('PATH',repr(str(tmp_path))).replace('ROW',repr(old_row()))
    app=AppTest.from_string(script).run(timeout=20);app.toggle[0].set_value(True).run()
    assert not app.exception
    button=next(b for b in app.button if b.label=='Geprüfte Kurseinheiten übernehmen')
    assert button.disabled
    next(c for c in app.checkbox if c.label.startswith('Ich habe die angezeigten')).set_value(True)
    button.click().run()
    assert not app.exception
    assert any('Vorschlag %' in df.value for df in app.dataframe)
    next(b for b in app.button if b.label=='Bestand und Regeln speichern').click().run()
    assert not app.exception
    from modules.storage.manager import StorageManager
    from modules.storage.local_backend import LocalJsonBackend
    from modules import pie_planner as pp
    saved=pp.load(StorageManager(user_id='owner',local_backend=LocalJsonBackend(tmp_path)),'Mein Pie')
    assert saved['config']['quote_units']=={'HALO':'USD'}
    assert saved['config']['holdings'][0]['Stückzahl']==1.23456789


def test_raw_chart_fallback_preserves_metadata_from_same_http_response(monkeypatch):
    from modules import provider_manager as pm
    payload={'chart':{'result':[{'meta':{'currency':'GBp','symbol':'SHEL.L'},
        'timestamp':[1796985000],'indicators':{'quote':[{'open':[100],'high':[101],'low':[99],'close':[100],'volume':[1000]}]}}]}}
    calls=[]
    def get(*args,**kwargs):
        calls.append(args[0]);return SimpleNamespace(status_code=200,raise_for_status=lambda:None,json=lambda:payload)
    monkeypatch.setattr(pm.requests,'get',get)
    frame=pm._raw_yahoo_chart_history('SHEL.L',period='5d')
    assert len(calls)==1 and frame.attrs[KEY]['currency']=='GBp'
