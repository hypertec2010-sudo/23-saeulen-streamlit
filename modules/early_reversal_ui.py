"""Compact explanations for the independent early-reversal column."""
import json
import pandas as pd
from modules.early_reversal import POLICY,fields

LEGEND='Frühe Drehung: 🟡 erste Stabilisierung · 🟢 mehrere frühe Signale · 🟠 Erholung weit gelaufen · 🔴 weiter schwach. Separate Tagesindikation; keine Kaufampel.'


def render_package(st,package):
    p=package if isinstance(package,dict) and package.get('policy')==POLICY else {}
    if not p.get('available'):
        st.info(p.get('reason') or 'Neu scannen, um frühe Drehhinweise zu berechnen.')
        diagnostic=p.get('ohlc_diagnostics') or {}
        if diagnostic.get('samples'):
            with st.expander('Betroffene Tageskerzen · Datenprüfung',expanded=False):
                st.caption('Bis zu drei Beispiele aus der verwendeten Historie. Diese Werte wurden weder entfernt noch korrigiert; eine kleine Abweichung ist allein kein Nachweis ihrer Ursache.')
                st.dataframe(pd.DataFrame([{'Datum':s['date'],**s['values'],'Fehler':'; '.join(s['problems'])}
                                           for s in diagnostic['samples']]),hide_index=True,use_container_width=True)
                st.download_button('OHLC-Diagnose herunterladen',json.dumps(diagnostic,ensure_ascii=False,indent=2),
                                   file_name='CHSM_OHLC_Diagnose.json',mime='application/json',key='early_ohlc_diagnose')
        return
    st.markdown('**'+p['label']+' · '+p['trend_context']+'**')
    st.write(p['reason'])
    st.write('Nächste Prüfung: '+p['next_check'])
    st.caption('Tagesbasis '+p['basis_date']+' · Die Hauptampel, Stops und Trade-Freigaben bleiben separat. Keine validierte Gewinnwahrscheinlichkeit.')
    for warning in p.get('warnings',[]):st.caption(warning)
    if p.get('evidence'):
        st.dataframe(pd.DataFrame([{'Hinweisart':e['family'],'Beleg':e['text']} for e in p['evidence']]),hide_index=True,use_container_width=True)
    with st.expander('Berechnungsregeln und Werte',expanded=False):
        st.write('Hinweisarten werden einmal gezählt: Kurs, Momentum, Volumen, Umkehrmuster. RSI/MACD/Divergenz bilden gemeinsam nur eine Hinweisart. Überverkauft allein ist kein positives Signal.')
        st.write('Gelb: Kursreaktion und mindestens eine weitere Hinweisart nach Schwäche. Grün: mindestens drei Hinweisarten plus Schluss über vorherigem 5-Tage-Hoch oder zwei Schlüsse über EMA10 nach frischer Rückeroberung. Neues 20-Tage-Schlusstief hat Vorrang. Weit gelaufene Erholungen erhalten Orange.')
        st.caption('Explizite Startheuristiken, keine empirisch kalibrierten Erfolgsquoten. Laufende Tageskerzen werden nicht verwendet. RSI14 verwendet einfache 14-Tage-Mittel der Kursänderungen; EMA10 ist kein SMA10.')
        st.json(p.get('metrics') or {})


def render_screener(st,frame):
    if not isinstance(frame,pd.DataFrame) or frame.empty:return
    with st.expander('Frühe Drehung · Gründe und nächste Prüfung',expanded=False):
        st.caption(LEGEND)
        symbols=list(dict.fromkeys(str(s) for s in frame.get('Ticker',[]) if str(s)))
        if not symbols:return
        ticker=st.selectbox('Aktie für Frühindikation',symbols,key='early_reversal_details')
        row=frame.loc[frame['Ticker'].astype(str)==ticker].iloc[0]
        render_package(st,row.get('__early_reversal'))
