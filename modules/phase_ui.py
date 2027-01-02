"""Phase 1 display. Never start a scan when filters change."""
import pandas as pd
from .phase_one import KEY,label
from .phase_history import report,daily_comparison


def detail(st,x):
    if not x:return
    st.write('**'+x['ticker']+'** · '+label(x))
    if x.get('phase'):
        st.caption(f"{x.get('source','Liste')} · {x['phase']} · {x['size']} Aktien · über MA20 {x['ma20']} % ({x['change']:+} PP) · über MA50 {x['ma50']} % · neue 20-Tage-Tiefs {x['lows']} %")
    else:st.caption('Listenbreite offen. Mindestens acht Aktien derselben Börse mit gemeinsamer Tagesbasis erforderlich.')
    if 'edge' in x:
        st.write(f"{x['reference']} · an {x['red']} Minustagen im Schnitt {x['edge']:+} Prozentpunkte relativ. Höheres Schlusstief {'ja' if x['higher'] else 'nein'} · über fünf Tage stärker {'ja' if x['better'] else 'nein'}.")
    else:st.caption('Stärke offen · keine passende Referenz oder weniger als drei Minustage.')
    st.write(f"Explosionsradar · 5-Tage-Spanne im {x['width']}. Perzentil · Richtung {x['bias']} · obere Marke {x['ceiling']:.2f} · untere Marke {x['floor']:.2f} · Volumen sinkt "+('offen' if x['quiet'] is None else 'ja' if x['quiet'] else 'nein'))
    if 'rotation' in x:
        st.write(f"{x['sector']} · {x['sector_n']} Aktien · relativ zur Liste {x['sector_excess']:+} PP · Veränderung {x['rotation']:+} PP.")
    else:st.caption((x.get('sector') or 'Branche unbekannt')+' · zu wenig Sektorvergleichsdaten.')


def headline(st,items):
    if not items:return
    phases={x['market']:x['phase'] for x in items.values() if x.get('phase')}
    leaders=[t for t,x in items.items() if x.get('leader')]
    leaders.sort(key=lambda t:(-items[t]['edge'],t))
    summary=' · '.join(m+' '+p for m,p in phases.items()) or 'Listenbreite offen'
    st.write(f"{summary} · ⭐ {len(leaders)} Erholungsführer" +
             (' ('+', '.join(leaders[:3])+')' if leaders else '') +
             f" · ⚡ {sum(x['tight'] for x in items.values())} enge Spannen")


def panel(st,items,key,expanded=False):
    if not items:return
    with st.expander(f"Marktbreite, Erholungsführer und Explosionsradar · {sum(bool(x.get('leader')) for x in items.values())} Führungswerte · {sum(x['tight'] for x in items.values())} enge Spannen",expanded=expanded):
        groups={}
        sectors={}
        for x in items.values():
            if x.get('phase'):
                groups[x['market'],x['day']]=x
            if 'rotation' in x:
                sectors[x['market'],x['sector']]=x
        for (m,d),x in groups.items():
            st.markdown(f"**{m} · {x['phase']}** · {d} · {x['size']} Aktien · über MA20 {x['ma20']} % ({x['change']:+} PP) · über MA50 {x['ma50']} % · neue Tiefs {x['lows']} %")
        if not groups:st.caption('Marktbreite offen · weniger als acht vergleichbare Werte je Börse.')
        st.caption('Die Phase beschreibt nur die geprüfte Liste. PP = Prozentpunkte. Ein enger Kursbereich lässt beide Richtungen zu.')
        filters={'Alle':lambda x:True,'Erholungsführer':lambda x:x.get('leader'),
                 'Stärke an Minustagen':lambda x:x.get('defensive'),
                 'Enge Spanne':lambda x:x['tight'],'Sektor legt zu':lambda x:x.get('flow')=='Zulegen'}
        choice=st.radio('Marktsignale filtern',list(filters),horizontal=True,key=key+'_phase')
        chosen=[x for x in items.values() if filters[choice](x)]
        chosen.sort(key=lambda x:(not x.get('leader'),not x['tight'],not x.get('defensive'),x['width'],x['ticker']))
        if len(chosen)==1:
            detail(st,chosen[0])
        elif chosen:
            st.dataframe(pd.DataFrame([{'Ticker':x['ticker'],'Hinweis':label(x),'Vergleich':x.get('reference','–'),
                'Minustage':x.get('red'),'Stärke PP':x.get('edge'),'Spanne Perzentil':x['width'],
                'Richtung':x['bias'],'Obere Marke':x['ceiling'],'Untere Marke':x['floor'],
                'Sektor':x['sector'],'Rotation PP':x.get('rotation')} for x in chosen]).round(3),hide_index=True)
            ticker=st.selectbox('Details zum Wert',[x['ticker'] for x in chosen],key=key+'_pick')
            detail(st,items[ticker])
        else:st.caption('Keine passenden Werte.')
        st.markdown('**Sektorrotation**')
        if sectors:
            st.dataframe([{'Markt':m,'Sektor':s,'Aktien':x['sector_n'],'Stärke 5T PP':x['sector_excess'],'Änderung PP':x['rotation'],'Tendenz':x['flow']} for (m,s),x in sorted(sectors.items(),key=lambda z:-z[1]['rotation'])],hide_index=True)
        else:st.caption('Mindestens zwei bekannte Sektoren mit je drei Aktien desselben Marktes erforderlich.')
        st.caption('Erholungsführer liegen an mindestens drei negativen Referenztagen im 20-Tage-Fenster durchschnittlich mindestens 0,5 PP und in mindestens 60 % der Fälle vorn, schlagen die Referenz über fünf Tage, bilden höhere Schlusstiefs und liegen über MA10. Kompression entspricht dem engsten Fünftel der jüngsten 5-Tage-Spannen. Sektorrotation vergleicht zwei aufeinanderfolgende 5-Tage-Fenster relativ zur Liste. Experimentell, keine Handelsfreigabe.')


def outcomes(st,book,key,full=False):
    from . import setup_twins, simulation_ui
    simulation_ui.render(st,book,key,full)
    setup_twins.render(st,book,key,full)
    with st.expander('Erfolgskontrolle · Marktphase, Signale und Benchmark'):
        history=(book or {}).get(KEY,{})
        if not history:
            st.caption('Beginnt mit dem nächsten gespeicherten Scan. Folgedaten kommen aus späteren regulären Analysen.')
            return
        n=st.selectbox('Handelstage ab Signal',[1,3,5,10,20],index=2,key=key+'_days_eh')
        cost=st.number_input('Modellkosten gesamt in Basispunkten',min_value=0,value=10,key=key+'_cost_eh')
        daily=daily_comparison(history,n,cost,full)
        if daily:
            st.markdown('**Top 5 gegen Ausgangsliste und Index**')
            st.dataframe(pd.DataFrame(daily).round(2),hide_index=True)
            st.caption('Gleichgewichtet je Starttag, danach Mittelwert über vollständig beobachtete Starttage. Kosten nur bei der Auswahl. Indexvergleich nur für gemeinsam belegte Zeiträume.')
        st.markdown('**Einzelbeobachtungen nach Signal**')
        table=report(history,n,cost,full)
        if table:st.dataframe(pd.DataFrame(table).round(2),hide_index=True)
        else:st.caption('Für diese Stufe fehlen Beobachtungen.')
        st.caption('Median je Gruppe ab erstem erfassten Schluss je Aktie und Tag, abzüglich Kosten. Vergleich in Prozentpunkten gegen den vorhandenen Index oder ETF und die gleichgewichtete Ausgangsliste vor Kosten, jeweils mit identischem Anfang und Ende. Listenvergleich nur bei vollständiger Gruppe ab acht Werten. Top 5 nach Trading-Score, wenn mehr als fünf Scores vorliegen. Offene Ergebnisse zählen nicht. Zeiträume können sich überschneiden. Keine Portfoliorendite oder simulierten Trades.')
