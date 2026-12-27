from pathlib import Path
import re
from streamlit.testing.v1 import AppTest

source=(Path(__file__).resolve().parents[1]/'legacy_app.py').read_text()
start=source.index('<style>',source.index('# ---------- UI Theme / CSS'))
sheet=source[start:source.index('</style>',start)+8]
patch=sheet[sheet.index('/* CHSM contrast:'):sheet.index('.metric-card{')]


def luminance(value):
    rgb=[n/255 for n in bytes.fromhex(value.lstrip('#'))]
    return sum(k*(x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4)
               for k,x in zip((.2126,.7152,.0722),rgb))


def test_contrast_and_scoping():
    assert 'stAlertContentInfo' in patch and 'aria-current="page"' in patch
    assert '-webkit-text-fill-color:currentColor !important' in patch
    assert 'stAlertContentWarning' not in patch
    rules=re.findall(r'([^{}]+)\{([^{}]*)\}',patch)
    assert len(rules)==6
    for selectors,body in rules:
        assert 'stAlertContentInfo' in selectors or 'stSidebarNavLink' in selectors
    colors=re.findall(r'(?<!-)color:(#[0-9a-f]{6}) !important',patch)
    backgrounds=re.findall(r'background-color:(#[0-9a-f]{6}) !important',patch)
    assert colors==['#f8fafc','#f8fafc','#bfdbfe']
    assert len(backgrounds)==4
    for fg in colors:
        for bg in backgrounds:
            assert (luminance(fg)+.05)/(luminance(bg)+.05)>4.5


def test_risk_messages_and_global_css():
    app=AppTest.from_string("""
import streamlit as st
from test_info_contrast_dx import sheet
from modules.risk_calculator import render_snapshot_calculator,RISK_BASIS_VERSION
st.markdown(sheet,unsafe_allow_html=True)
b=dict(ticker='DELL',version=RISK_BASIS_VERSION,price=369.71,fingerprint='demo',atr_pct=6.,stop=None,target=372.04)
render_snapshot_calculator(st,dict(Ticker='DELL',__risk_basis=b))
""").run(timeout=20)
    assert not app.exception
    app.selectbox[0].select('ATR-Vergleich').run()
    assert not app.exception
    assert patch in app.markdown[0].value
    assert any('Strukturstop' in i.value for i in app.info)
    assert any('ATR-Vergleich' in i.value for i in app.info)
