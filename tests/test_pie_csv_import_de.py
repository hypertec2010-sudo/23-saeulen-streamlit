from copy import deepcopy
from io import BytesIO
from pathlib import Path
import pandas as pd
import pytest
from modules import pie_csv_import as imp
from modules import pie_planner as pp

DATA=b'''"Slice","Name","Invested value","Value","Result","Owned quantity","Dividends gained","Dividends cash","Dividends reinvested"
"HALO","Example Company",100,110,10,"1.23456789","N/A","N/A","N/A"
"ABC","Other Company",200,190,-10,"0.04303934","N/A","N/A","N/A"
"Total","Example Pie",300,300,0,"-","6.13","0","6.13"'''
FRAME=pd.DataFrame([{'Ticker':'HALO','__env_sector':'Tech'},{'Ticker':'ABC.TO','__env_sector':'Finance'}])


def test_exact_export_format_and_total_do_not_create_cash_or_positions():
    p=imp.parse(DATA)
    assert len(p['rows'])==2 and p['rows'][0]['quantity']==1.23456789
    assert p['rows'][1]['quantity']==.04303934
    assert p['total']['name']=='Example Pie'
    assert not any(r['source']=='TOTAL' for r in p['rows'])


def test_missing_notation_requires_mapping_no_automatic_suffix_or_name_guess():
    p=imp.parse(DATA);m=imp.mapping_table(p,FRAME,{})
    assert m.iloc[0]['Ticker']=='HALO' and m.iloc[1]['Ticker']==''
    with pytest.raises(ValueError):imp.prepare(p,m,FRAME,{},quantity_date='2026-12-01')


def test_full_replacement_is_idempotent_preserves_cash_rules_and_remembers_mapping():
    p=imp.parse(DATA);config={'holdings':[{'Ticker':'OLD','Stückzahl':100.,'Gruppe':'Tech'}],
                           'cash':123.,'rules':{'max_equity':80},'currency':'EUR'}
    before=deepcopy(config);m=imp.mapping_table(p,FRAME,config);m.loc[1,'Ticker']='ABC.TO'
    updated,removed=imp.prepare(p,m,FRAME,config,quantity_date='2026-12-01')
    assert removed==['OLD'] and updated['cash']==123. and updated['rules']==config['rules']
    assert updated['holdings'][1]['Gruppe']=='Finance'
    assert updated['holdings'][0]['Stückzahl']==1.23456789
    assert config==before
    newmapping=imp.mapping_table(p,FRAME,updated)
    again,removed=imp.prepare(p,newmapping,FRAME,updated,quantity_date='2026-12-01')
    assert again==updated and removed==[]
    assert newmapping.iloc[1]['Ticker']=='ABC.TO'
    assert 'Istwert' not in updated['holdings'][0]


@pytest.mark.parametrize('bad',[b'',b'Action,Ticker,Quantity\nBuy,HALO,1',DATA.replace(b'1.23456789',b'-1'),
    DATA.replace(b'1.23456789',b'NaN'),DATA.replace(b'1.23456789',b'inf'),
    DATA.replace(b'"ABC"',b'"HALO"'),DATA.replace(b'"Owned quantity"',b'"Quantity"'),
    DATA+b'\n"broken","row"',b'\xff\xfe',b'X'*(imp.MAX_BYTES+1)])
def test_malformed_wrong_export_duplicate_negative_or_missing_quantities_block_whole_import(bad):
    with pytest.raises(ValueError):imp.parse(bad)


@pytest.mark.parametrize('target',['HALO','',None,float('nan'),'BAD/TICKER'])
def test_missing_duplicate_or_invalid_destination_never_silently_combines_holdings(target):
    p=imp.parse(DATA);m=imp.mapping_table(p,FRAME,{})
    m.loc[1,'Ticker']=target
    with pytest.raises(ValueError):imp.prepare(p,m,FRAME,{},quantity_date='2026-12-01')


def test_semicolon_decimal_comma_and_utf8_bom_supported():
    p=imp.parse('\ufeffSlice;Name;Owned quantity\nHALO;Example;"1,23456789"'.encode())
    assert p['rows'][0]['quantity']==1.23456789


def test_mapping_cannot_modify_csv_quantities_or_reorder_association():
    p=imp.parse(DATA);m=imp.mapping_table(p,FRAME,{'pie_csv_mapping':{'ABC':'ABC.TO'}})
    m.loc[0,'Stückzahl']=99999
    config,_=imp.prepare(p,m.iloc[::-1],FRAME,{},quantity_date='2026-12-01')
    assert config['holdings'][0]['Ticker']=='HALO' and config['holdings'][0]['Stückzahl']==1.23456789


def test_future_quantity_date_rejected():
    p=imp.parse(DATA);m=imp.mapping_table(p,FRAME,{'pie_csv_mapping':{'ABC':'ABC.TO'}})
    with pytest.raises(ValueError):imp.prepare(p,m,FRAME,{},quantity_date='2099-12-01')


def test_user_mapping_persists_in_normal_pie_namespace():
    class Storage:
        user_id='owner';data=None
        def load_namespace(self,*a,**k):return deepcopy(self.data)
        def save_namespace(self,ns,data):self.data=deepcopy(data);return True
    p=imp.parse(DATA);m=imp.mapping_table(p,FRAME,{'pie_csv_mapping':{'ABC':'ABC.TO'}})
    config,_=imp.prepare(p,m,FRAME,{},quantity_date='2026-12-01')
    st=Storage();pp.save(st,'Example',dict(owner='owner',config=config,history={},reviews=[]))
    assert pp.load(st,'Example')['config']['pie_csv_mapping']=={'HALO':'HALO','ABC':'ABC.TO'}


def test_ui_preview_apply_then_save_remembers_mapping_without_provider_calls(monkeypatch):
    import streamlit
    monkeypatch.setattr(streamlit,"file_uploader",streamlit.file_uploader)
    from streamlit.testing.v1 import AppTest
    script='''import streamlit as st
import pandas as pd
from io import BytesIO
from copy import deepcopy
from hashlib import sha256
from modules.pie_planner_ui import render
key='pie_dc_'+sha256(b'owner|Mein Pie').hexdigest()[:16]
st.session_state.setdefault(key,{'owner':'owner','history':{},'reviews':[],
 'config':{'holdings':[{'Ticker':'HALO','Stückzahl':10.,'Gruppe':'Tech'},{'Ticker':'ABC.TO','Stückzahl':10.,'Gruppe':'Finance'}],
           'pie_csv_mapping':{'ABC':'ABC.TO'},'cash':20.,'currency':'EUR'}})
class Storage:
    user_id='owner'
    def load_namespace(self,*a,**k):return st.session_state.get('saved')
    def save_namespace(self,ns,data):st.session_state.saved=deepcopy(data);return True
original=st.file_uploader
def upload(label,*a,**k):
    return BytesIO(DATA) if label.startswith('Pie-CSV') else original(label,*a,**k)
st.file_uploader=upload
frame=pd.DataFrame([{'Ticker':'HALO','__env_sector':'Tech'},{'Ticker':'ABC.TO','__env_sector':'Finance'}])
render(st,frame,storage=Storage(),watchlist='Example')
'''.replace('DATA',repr(DATA))
    app=AppTest.from_string(script).run(timeout=20)
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert any('Vollständiger Ersatz' in w.value for w in app.caption)
    assert app.session_state['pie_dc_'+__import__('hashlib').sha256(b'owner|Mein Pie').hexdigest()[:16]]['config']['holdings'][0]['Stückzahl']==10.
    next(b for b in app.button if b.label=='Vollständigen Pie-Bestand aus CSV übernehmen').click().run()
    assert not app.exception
    next(b for b in app.button if b.label=='Bestand und Regeln speichern').click().run()
    assert not app.exception
    saved=app.session_state['saved']['config']
    assert saved['pie_csv_mapping']['ABC']=='ABC.TO'
    assert [r['Ticker'] for r in saved['holdings']]==['ABC.TO','HALO']
    assert saved['holdings'][1]['Stückzahl']==1.23456789 and saved['cash']==20.
    assert app.session_state['saved']['revision']==1
    app.run()
    assert not app.exception
    editor=next(df.value for df in app.dataframe if 'Im Pie' in df.value)
    assert editor.loc[editor['Ticker']=='HALO','Stückzahl'].iloc[0]==1.23456789
