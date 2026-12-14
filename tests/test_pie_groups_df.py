from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import pandas as pd
import pytest
from modules.pie_groups import sector,resolve,fill_missing
from modules.pie_planner_ui import _seed
from modules.pie_csv_import import parse,mapping_table,prepare


@pytest.mark.parametrize('placeholder',['','-',float('nan'),pd.NA,'Unbekannt','N/A'])
def test_empty_prior_group_does_not_mask_available_scan_sector(placeholder):
    frame=pd.DataFrame([{'Ticker':'HALO','__env_sector':'Technology'}])
    config={'holdings':[{'Ticker':'HALO','Gruppe':placeholder,'Stückzahl':1.23456789}]}
    seed=_seed(frame,config)
    assert seed.iloc[0]['Gruppe']=='Technology' and seed.iloc[0]['Stückzahl']==1.23456789


@pytest.mark.parametrize('key',['__env_sector','Sektor','Sector','sector','sector_label'])
def test_existing_scan_column_names_can_supply_sector_without_new_requests(key):
    assert resolve(scan={key:'Technology'})=='Technology'


def test_placeholder_sector_does_not_mask_valid_label_or_info():
    assert sector({'sector':'-','sector_label':'Technology','info':{'sector':'Different'}})=='Technology'
    assert sector({'sector':'-','sector_label':'Unbekannt','info':{'sector':'Technology'}})=='Technology'
    source=(Path(__file__).parents[1]/'modules/live_monitor.py').read_text()
    assert '"__env_sector": _pie_sector_df(r)' in source


def test_custom_risk_groups_are_never_overwritten_by_sector_or_bulk_fill():
    assert resolve({'Gruppe':'Software'}, {'__env_sector':'Technology'})=='Software'
    h=[{'Ticker':'HALO','Gruppe':'Software','Stückzahl':1.}, {'Ticker':'OTHER','Gruppe':'','Stückzahl':2.}]
    before=deepcopy(h);filled=fill_missing(h,'Technology')
    assert filled[0]['Gruppe']=='Software' and filled[1]['Gruppe']=='Technology' and h==before
    assert [r['Stückzahl'] for r in filled]==[1.,2.]


def test_no_sector_is_not_guessed_from_name_or_ticker():
    assert resolve(scan={'Ticker':'MSFT','Name':'Microsoft'})==''
    with pytest.raises(ValueError):fill_missing([{'Ticker':'HALO'}],'Unbekannt')


def test_csv_mapping_and_apply_backfill_existing_empty_groups():
    p=parse(b'Slice,Name,Owned quantity\nHALO,Example,1.23456789')
    frame=pd.DataFrame([{'Ticker':'HALO','Sektor':'Technology'}])
    config={'holdings':[{'Ticker':'HALO','Gruppe':'-','Stückzahl':2.}]}
    mapping=mapping_table(p,frame,config)
    assert mapping.iloc[0]['Gruppe']=='Technology'
    mapping.loc[0,'Gruppe']=''
    updated,_=prepare(p,mapping,frame,config,quantity_date='2026-12-01')
    assert updated['holdings'][0]['Gruppe']=='Technology'


def test_real_ui_existing_import_can_fill_all_groups_once_then_save_without_reimport(monkeypatch):
    from streamlit.testing.v1 import AppTest
    script='''import streamlit as st
import pandas as pd
from copy import deepcopy
from hashlib import sha256
from modules.pie_planner_ui import render
key='pie_dc_'+sha256(b'owner|Mein Pie').hexdigest()[:16]
st.session_state.setdefault(key,{'owner':'owner','history':{},'reviews':[],'revision':1,
 'config':{'holdings':[{'Ticker':'HALO','Stückzahl':1.23456789,'Gruppe':''},
                       {'Ticker':'OTHER','Stückzahl':2.34567891,'Gruppe':''}],
           'pie_csv_mapping':{'HALO':'HALO','OTHER':'OTHER'},'cash':20.,'currency':'EUR'}})
class Storage:
    user_id='owner'
    def load_namespace(self,*a,**k):return st.session_state.get('saved')
    def save_namespace(self,ns,data):st.session_state.saved=deepcopy(data);return True
render(st,pd.DataFrame([{'Ticker':'HALO'},{'Ticker':'OTHER'}]),storage=Storage(),watchlist='Example')
'''
    app=AppTest.from_string(script).run(timeout=20)
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert any('2 ausgewählte Pie-Aktien' in item.value for item in app.info)
    next(t for t in app.text_input if t.label=='Gemeinsame Risikogruppe für die fehlenden Angaben').set_value('Software / Technologie')
    next(b for b in app.button if b.label=='Fehlende Gruppen ergänzen').click().run()
    assert not app.exception
    editor=next(df.value for df in app.dataframe if 'Im Pie' in df.value)
    assert set(editor['Gruppe'])=={'Software / Technologie'}
    assert list(editor['Stückzahl'])==[1.23456789,2.34567891]
    next(b for b in app.button if b.label=='Bestand und Regeln speichern').click().run()
    assert not app.exception
    config=app.session_state['saved']['config']
    assert all(r['Gruppe']=='Software / Technologie' for r in config['holdings'])
    assert config['pie_csv_mapping']=={'HALO':'HALO','OTHER':'OTHER'} and config['cash']==20.
