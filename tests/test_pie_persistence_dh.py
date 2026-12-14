from copy import deepcopy
from pathlib import Path
import pandas as pd
import pytest
from modules import pie_directory as d
from modules import pie_planner as pp
from modules.storage.manager import StorageManager
from modules.storage.local_backend import LocalJsonBackend
from modules.storage.base import StorageResult


def manager(path,owner='owner',primary=None):
    return StorageManager(user_id=owner,local_backend=LocalJsonBackend(path),primary_backend=primary)


def book():
    return dict(owner='owner',config=dict(input_mode='shares',currency='EUR',cash=250.,quantity_date='2026-12-01',
        holdings=[{'Ticker':'HALO','Gruppe':'Technology','Stückzahl':1.234567890123}],
        pie_csv_mapping={'BrokerSymbol':'HALO'}),history={},reviews=[])


def test_fresh_manager_reads_full_saved_pie_and_named_directory_after_restart(tmp_path):
    first=manager(tmp_path)
    d.save_book(first,'Chip Pie',book())
    second=manager(tmp_path)
    assert d.read(second)['names']==['Chip Pie'] and d.read(second)['last_name']=='Chip Pie'
    loaded=d.load_book(second,'Chip Pie')
    assert loaded['config']==book()['config']
    assert loaded['config']['holdings'][0]['Stückzahl']==1.234567890123


def test_names_are_user_scoped_and_two_pies_do_not_overwrite_each_other(tmp_path):
    st=manager(tmp_path);d.save_book(st,'Chip Pie',book());other=book();other['config']['cash']=999.
    d.save_book(st,'Software',other)
    fresh=manager(tmp_path)
    assert d.read(fresh)['names']==['Chip Pie','Software'] and d.read(fresh)['last_name']=='Software'
    assert d.load_book(fresh,'Chip Pie')['config']['cash']==250.
    assert d.load_book(fresh,'Software')['config']['cash']==999.
    assert d.read(manager(tmp_path,'other'))['names']==[]
    with pytest.raises(ValueError):d.load_book(manager(tmp_path,'other'),'Chip Pie')


def test_missing_or_differently_spelled_name_produces_clear_error_not_empty_pie(tmp_path):
    st=manager(tmp_path);d.save_book(st,'Chip Pie',book())
    with pytest.raises(ValueError,match='ursprünglichen Pie-Namen'):d.load_book(st,'chip pie')
    assert d.load_book(st,'Chip Pie')['config']==book()['config']


def test_legacy_named_book_still_loads_without_index_and_is_indexed_explicitly(tmp_path):
    st=manager(tmp_path);pp.save(st,'Alter Pie',book())
    assert d.read(st)['names']==[]
    assert d.load_book(st,'Alter Pie')['config']==book()['config']
    d.remember(st,'Alter Pie')
    assert d.read(manager(tmp_path))['names']==['Alter Pie']


def test_corrupt_or_other_owner_directory_does_not_get_overwritten(tmp_path):
    st=manager(tmp_path)
    st.save_namespace(d.NAMESPACE,dict(schema=1,owner='other',names=['Secret'],last_name='Secret'))
    with pytest.raises(ValueError):d.read(st)
    saved=d.save_book(st,'Chip Pie',book())
    assert saved['_directory_warning']
    assert st.load_result(d.NAMESPACE,force_refresh=True).data['owner']=='other'
    assert d.load_book(st,'Chip Pie')['config']==book()['config']


def test_stale_remote_shadow_of_local_fallback_does_not_report_durable_success(tmp_path):
    prior=dict(book(),policy=pp.POLICY);prior['config']=dict(prior['config'],cash=10.)
    class Remote:
        name='fake-cloud'
        def load(self,owner,ns):return StorageResult(ok=True,found=True,data=deepcopy(prior),backend=self.name)
        def save(self,*args):return StorageResult(ok=False,error='offline',backend=self.name)
    st=manager(tmp_path,primary=Remote())
    with pytest.raises(RuntimeError,match='Cloud-Speichern ist fehlgeschlagen'):d.save_book(st,'Chip Pie',book())
    assert st.degraded
    assert st.local.load('owner',pp.namespace('Chip Pie')).data['config']['cash']==250.


def test_index_write_failure_keeps_verified_book_and_reports_partial_success(tmp_path,monkeypatch):
    st=manager(tmp_path);original=st.save_result
    def save(ns,data):
        if ns==d.NAMESPACE:return StorageResult(ok=False,error='full',backend='local-json')
        return original(ns,data)
    monkeypatch.setattr(st,'save_result',save)
    saved=d.save_book(st,'Chip Pie',book())
    assert 'Namensliste' in saved['_directory_warning']
    assert d.load_book(manager(tmp_path),'Chip Pie')['config']==book()['config']


def script(path):
    return '''import streamlit as st
import pandas as pd
from modules.storage.manager import StorageManager
from modules.storage.local_backend import LocalJsonBackend
from modules.pie_planner_ui import render
storage=StorageManager(user_id='owner',local_backend=LocalJsonBackend(PATH))
render(st,pd.DataFrame(),storage=storage,watchlist='Ohne Scan')
'''.replace('PATH',repr(str(path)))


def test_two_actual_streamlit_sessions_restore_named_holdings_without_csv_or_scan(tmp_path):
    from streamlit.testing.v1 import AppTest
    d.save_book(manager(tmp_path),'Chip Pie',book())
    first=AppTest.from_string(script(tmp_path)).run(timeout=20)
    first.toggle[0].set_value(True).run()
    assert not first.exception
    assert first.text_input[0].value=='Chip Pie'
    editor=next(df.value for df in first.dataframe if 'Im Pie' in df.value)
    assert editor.iloc[0]['Stückzahl']==1.234567890123 and editor.iloc[0]['Im Pie']
    next(n for n in first.number_input if n.label.startswith('Freie Liquidität')).set_value(300.)
    next(b for b in first.button if b.label=='Bestand und Regeln speichern').click().run()
    assert not first.exception and any('zurückgelesen' in s.value for s in first.success)
    second=AppTest.from_string(script(tmp_path)).run(timeout=20)
    second.toggle[0].set_value(True).run()
    assert not second.exception
    assert second.text_input[0].value=='Chip Pie'
    assert next(n for n in second.number_input if n.label.startswith('Freie Liquidität')).value==300.
    loaded=d.load_book(manager(tmp_path),'Chip Pie')
    assert loaded['config']['pie_csv_mapping']=={'BrokerSymbol':'HALO'}


def test_real_ui_switches_saved_pies_and_reports_wrong_manual_name(tmp_path):
    from streamlit.testing.v1 import AppTest
    st=manager(tmp_path);d.save_book(st,'Chip Pie',book());other=book();other['config']['cash']=900.
    d.save_book(st,'Software',other)
    app=AppTest.from_string(script(tmp_path)).run(timeout=20)
    app.toggle[0].set_value(True).run()
    assert next(n for n in app.number_input if n.label.startswith('Freie Liquidität')).value==900.
    next(s for s in app.selectbox if s.label=='Gespeicherte Pies').set_value('Chip Pie').run()
    assert not app.exception and app.text_input[0].value=='Chip Pie'
    assert next(n for n in app.number_input if n.label.startswith('Freie Liquidität')).value==250.
    app.text_input[0].set_value('Gibt es nicht').run()
    next(b for b in app.button if b.label=='Gespeicherten Pie laden').click().run()
    assert not app.exception and any('kein gespeicherter Pie' in e.value for e in app.error)


def test_empty_scan_entry_point_is_wired_into_actual_app():
    source=(Path(__file__).parents[1]/'legacy_app.py').read_text()
    assert '_render_pie_without_scan_dh(st, pd.DataFrame(), storage=_storage_v280' in source


def test_requested_cloud_without_backend_does_not_claim_cloud_success(tmp_path):
    st=StorageManager(user_id='owner',local_backend=LocalJsonBackend(tmp_path),requested_backend='supabase')
    with pytest.raises(RuntimeError,match='nur lokal gespeichert'):d.save_book(st,'Chip Pie',book())
    assert st.local.load('owner',pp.namespace('Chip Pie')).data['config']==book()['config']
