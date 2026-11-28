"""Read-only focus-zone chart and evidence table."""
import pandas as pd
from modules.focus_zones import focus_brief


def focus_figure(package):
    import plotly.graph_objects as go
    chart=package.get('chart') or []
    fig=go.Figure(go.Candlestick(x=[c['date'] for c in chart],open=[c['open'] for c in chart],
                  high=[c['high'] for c in chart],low=[c['low'] for c in chart],close=[c['close'] for c in chart],name='Tageskurs'))
    for i,z in enumerate(package.get('zones',[]),1):
        fig.add_hrect(y0=z['low'],y1=z['high'],fillcolor='#38bdf8',opacity=.18,line_width=1,
                      annotation_text=f"F{i} · {z['count']} Signalarten",annotation_position='top left')
    fig.update_layout(height=650,xaxis_rangeslider_visible=False,dragmode='pan',
                      yaxis_title=package.get('currency',''),margin=dict(l=15,r=15,t=35,b=20))
    fig.update_xaxes(rangebreaks=[dict(bounds=['sat','mon'])])
    return fig


def render_focus_zones(st, package):
    with st.expander('Fokus-Zonen · gemeinsame Chart-Signale',expanded=False):
        if not isinstance(package,dict) or not package.get('available'):
            st.info((package or {}).get('reason') or 'Neu scannen, um die Fokus-Zonen zu berechnen.')
            return
        st.caption(f"Abgeschlossene Tagesbasis: {package['basis_date']} · {package.get('currency','')} · Abstand zum letzten Tagesschluss")
        if package.get('stale'):
            st.warning('Tagesbasis veraltet. Vor einer aktuellen Einstiegsprüfung neue Daten laden.')
        from modules.focus_reading import interpret_focus
        reading=interpret_focus(package)
        st.markdown('**'+reading['headline']+'**')
        view=st.radio('Einordnung für', ['Möglicher Einstieg', 'Bestehende Position'], horizontal=True, key='focus_reading_view')
        st.write(reading['position'] if view=='Bestehende Position' else reading['entry'])
        st.markdown('**Interessant wird es, wenn …**')
        st.write(reading['interesting'])
        st.markdown('**Dagegen spricht …**')
        st.write(reading['against'])
        st.markdown('**Die bullische Annahme gilt nicht mehr, wenn …**')
        st.write(reading['invalid'])
        st.caption('Bestätigungsmarke und Strukturgrenze dienen der Beobachtung. Der Spielraum ist eine Kursdistanz, kein CRV und kein Kursziel. Alle Aussagen beziehen sich auf die gespeicherte Tagesbasis.')
        st.write(focus_brief(package))
        st.caption(package['reason']+' MA20/50/200 zählen zusammen als eine Signalart. Die Zone allein bestätigt keinen Wendepunkt.')
        if not package['zones']:
            return
        st.plotly_chart(focus_figure(package),use_container_width=True,config={'scrollZoom':True,'displaylogo':False})
        st.dataframe(pd.DataFrame([{'Zone':f'F{i}', 'Preisband':f"{z['low']:.2f}–{z['high']:.2f}",
            'Lage':z['role'],'Abstand %':round(z['distance_pct'],2),'Signalarten':', '.join(z['families']),
            'Nächste Prüfung':z['action']} for i,z in enumerate(package['zones'],1)]),hide_index=True,use_container_width=True)
        for i,z in enumerate(package['zones'],1):
            st.markdown(f'**F{i} · Einzelbelege**')
            st.dataframe(pd.DataFrame([{'Signal':e['label'],'Kurs':e['price'],'Belegdatum':e['date']} for e in z['evidence']]),
                         hide_index=True,use_container_width=True)
        fib=package.get('fibonacci') or {}
        if fib.get('available'):
            st.caption('Fibonacci: '+fib['summary'])
