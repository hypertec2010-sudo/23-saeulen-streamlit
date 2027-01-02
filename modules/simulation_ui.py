"""Simulation view over stored scans. Selections never mutate recorded plans."""
import pandas as pd
from . import trade_simulation as sim


def render(st,book,key,full=False):
    stage='full' if full else 'base'
    data=[e for e in (book or {}).get(sim.KEY,{}).values() if e['stage']==stage]
    prefix=key+'_ej_'+stage+'_'
    with st.expander('Handelssimulation · Strategien und CRV-Grenze 1,5R'):
        if not data:
            st.caption('Noch keine gespeicherten Kurzfrist- oder Swing-Pläne für diese Stufe. Die Simulation nutzt reguläre Scans ab v30.21ej.')
            return
        if not st.toggle('Simulation auswerten',key=prefix+'show'):
            return
        a,b,c=st.columns(3)
        horizon=a.selectbox('Handelsstil',['Kurzfrist','Swing'],key=prefix+'h')
        days=b.selectbox('Maximale Handelstage',[3,5,10,20],index=1 if horizon=='Kurzfrist' else 2,key=prefix+'days_'+horizon)
        market=c.selectbox('Börse',['Alle']+sorted({e['market'] for e in data}),key=prefix+'m')
        events=[e for e in data if horizon in e['plans'] and market in ('Alle',e['market'])]
        if not events:
            st.caption('Für diese Auswahl gibt es noch keinen Plan.')
            return
        signals=sorted({s for e in events for s in e['plans'][horizon]['signals']})
        kind=st.selectbox('Enthaltenes Signal',['Alle']+signals,key=prefix+'kind')
        if kind!='Alle':
            events=[e for e in events if kind in e['plans'][horizon]['signals']]
        a,b,c=st.columns(3)
        entry=a.selectbox('Einstieg',sim.ENTRIES,key=prefix+'entry')
        stop=b.selectbox('Startstop',sim.STOPS,key=prefix+'stop')
        exit_mode=c.selectbox('Ausstieg',sim.EXITS,key=prefix+'exit')
        fee,spread,slip,multiple=5,6,2,1.8
        if st.toggle('Modellkosten und ATR ändern',key=prefix+'cost'):
            a,b,c,d=st.columns(4)
            fee=a.number_input('Gebühr je Seite (bp)',0,500,fee,key=prefix+'fee')
            spread=b.number_input('Gesamtspread (bp)',0,500,spread,key=prefix+'spread')
            slip=c.number_input('Slippage je Seite (bp)',0,500,slip,key=prefix+'slip')
            multiple=d.number_input('ATR-Faktor',0.1,10.0,multiple,0.1,key=prefix+'atr')
        params=dict(fee=fee,spread=spread,slip=slip,multiple=multiple)
        st.caption(f'Je Seite {fee} bp Gebühren, {spread/2:g} bp halber Spread und {slip} bp Slippage. 1 bp = 0,01 %. ATR(14) am Signaltag × {multiple:g}. Nur Long, keine Orders.')
        rows=[sim.simulate(e,horizon,entry,stop,exit_mode,days,**params) for e in events]
        mature=[r for r in rows if r['reif']]
        paired=[r for r in mature if r['Plan-CRV'] is not None]
        missing=sum(r['Plan-CRV'] is None for r in rows)
        st.write(f"**{len(events)} Pläne · {len(mature)} auswertbar · {len(paired)} im CRV-Vergleich** · {missing} ohne prüfbares Plan-CRV")
        st.caption(f'Für alle Varianten zählen erst {days+sim.WAIT} vollständige Folgetage. Damit fließen frühe Stopps und spätere Ausstiege derselben Signalgruppe gemeinsam ein. Einzelfälle zeigen den Zwischenstand.')
        if paired:
            checks=list(sim.gates(rows))
            delta=checks[2]['Je Ausgangssignal %']-checks[0]['Je Ausgangssignal %']
            st.write(f"**1,5R gegenüber ohne Grenze** · {delta:+.3f} Prozentpunkte je Ausgangssignal · {checks[-1]['Trades']} ausgeführte Modelltrades unter 1,5R.")
            if not checks[-1]['Trades'] or not checks[2]['Trades']:
                st.caption('Ein beidseitiger Vergleich ist noch nicht möglich. In mindestens einer Gruppe fehlen Trades.')
            elif min(checks[-1]['Trades'],checks[2]['Trades'])<30:
                st.caption('Weniger als 30 Trades in mindestens einer Gruppe. Ergebnis nur als erste Beobachtung lesen.')
            st.dataframe(pd.DataFrame(checks).round(4),hide_index=True)
        else:
            st.caption('Für die 1,5R-Prüfung fehlen noch vergleichbare abgeschlossene Zeiträume mit Ziel.')
        st.caption('Das Plan-CRV nutzt die ursprüngliche Prüfmarke, den gewählten Plan-Stop und das belegte Ziel vor Kosten. Alle Schwellen verwenden dieselben Fälle mit bekanntem CRV. Gefilterte und nicht ausgelöste Pläne zählen je Ausgangssignal mit 0 %. Ø Trade zählt nur ausgeführte Trades. Profitfaktor = Summe positiver durch absolute Summe negativer Nettorenditen, ohne Verlust offen.')
        if st.toggle('Alle 18 Strategievarianten vergleichen',key=prefix+'all'):
            st.dataframe(pd.DataFrame(sim.compare(events,horizon,days,**params)).round(3),hide_index=True)
            st.caption('Kennzahlen ohne Filter. Zeit und Trailing erlauben auch Pläne ohne Ziel. Effekt 1,5R = Änderung in Prozentpunkten je Ausgangssignal auf derselben Teilmenge mit bekanntem CRV. Positive Werte sprechen in dieser Stichprobe für die Grenze. Zeitablauf begrenzt jede Variante.')
        if st.toggle('Einzelfälle und offene Pläne',key=prefix+'details'):
            detail=pd.DataFrame(rows).sort_values('Signal',ascending=False)
            first=['Aktie','Signal','Status','reif','Plan-CRV','CRV bei Kauf','Netto %','Netto R']
            st.dataframe(detail.reindex(columns=first+[c for c in detail if c not in first]).round(5),hide_index=True)
        st.caption('Ausbruch = Schluss über Prüfmarke binnen fünf Tagen, Kauf zur Folgeeröffnung. Rücktest = danach Kauflimit an der Prüfmarke bis Tag sechs. Stop und Ziel am selben Tag werden im Zweifel als Stop gewertet. Kurslücken werden zur Eröffnung abgerechnet. Trailing steigt ab dem Folgetag mit dem höchsten Schluss abzüglich ATR-Abstand. Überlappende Signale sind möglich. Keine Depotperformance oder automatische Änderung der 1,5R-Regel.')
