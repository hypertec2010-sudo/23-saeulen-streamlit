"""Experimental daily signals for the individual analysis. No provider calls."""
from copy import deepcopy
import pandas as pd
from . import opportunities as op, live_priorities as live, radar_weighting as weights
from .chart_patterns import build_chart_patterns
from .risk_comparison import from_hits


def prepare(result, score, storage, *, capture=False, now=None):
    if now is None:
        now = pd.Timestamp.now(tz='UTC')
    ticker = str(result.get('ticker') or '').strip().upper()
    horizon = str(result.get('horizon_label') or 'unbekannt')
    scope = ('single-dy', ticker, horizon, 'Ausgewogen')
    out = dict(ticker=ticker, horizon=horizon, plans={}, book=None, warning='', error='')
    try:
        key, book = op.read(storage, scope, capture)
        out['book'] = book
    except Exception:
        book = dict(scores={}, events={})
        out['warning'] = 'Verlauf nicht verfügbar. Kein Vergleich mit früheren Analysen und keine Speicherung.'
    try:
        p = build_chart_patterns(result, now=now)
        if not p['available']:
            raise ValueError(p['reason'])
        price = op.num(result.get('price'))
        if price is not None and abs(price-p['chart'][-1]['close']) > 1e-6 * price:
            score = None
        row = {'Ticker':ticker, 'Sofort-Score':score, '__chart_patterns':p, op.KEY:op.evidence(result,p)}
        bars, _, hits, notes = op.inspect_row(row,book,now)
        out.update(from_hits(bars,hits), hits=hits, notes=notes, unit=p['currency'], close=bars[-1]['close'])
    except ValueError as exc:
        out['error'] = str(exc) or 'Tagesbasis nicht prüfbar.'
        return out
    except Exception:
        out['error'] = 'Tagesdaten oder Vergleichsverlauf nicht lesbar.'
        return out
    if capture and out['book'] is not None:
        try:
            updated = deepcopy(book)
            updated.setdefault(live.KEY,{})
            op.record(updated,[row],now)
            if updated != book and (not storage.save_namespace(key,updated) or storage.degraded):
                raise ValueError('Speicherfehler')
            out['book'] = updated
        except Exception:
            out['warning'] = 'Neue Auswertung konnte nicht sicher gespeichert werden. Angezeigt wird der bisherige Verlauf.'
    return out


def fmt(value):
    return 'offen' if value is None else f'{value:.4f}'.rstrip('0').rstrip('.').replace('.',',')


def brief(data, package, name):
    start = f'Experimentell · {name} · '
    if data['error']:
        return start+'Nicht prüfbar. '+data['error']
    if (not package['available'] or package['stale'] or package['basis_date'] != data['day']
            or package['ticker'].strip().upper() != data['ticker']):
        return start+'Keine gemeinsame aktuelle Tagesbasis.'
    plan = data['plans'].get(name)
    if not plan:
        return start+'Kein passender Hinweis auf der geprüften Tagesbasis.'
    w = data['priorities'][name]
    resistance = ('Ein höherer Widerstand ist noch offen.' if plan['target'] is None else
                  f"Nächster belegter Widerstand bei {fmt(plan['target'])} {data['unit']}.")
    return (start+weights.label(w)+' · '+', '.join(plan['signals'])+'. '
            f"Auf einen Tagesschluss über {fmt(plan['entry'])} {data['unit']} achten. "
            f"Ein vorheriger Schluss unter {fmt(plan['stop'])} verwirft den Hinweis. "+resistance)


def overlay(fig, data, choice):
    import plotly.graph_objects as go
    if choice == 'Aus' or not data['plans'] or not fig.data:
        return fig
    x = fig.data[0].x
    if x is None or len(x)<2:
        return fig
    marks = {}
    for name,plan in data['plans'].items():
        if choice in ('Beide',name):
            for role in ('entry','stop','target'):
                if plan[role] is not None:
                    marks.setdefault((role,plan[role]),[]).append(name)
    styles = {'entry':('Prüfmarke','#45dcca','solid'), 'stop':('Strukturgrenze','#ff8293','dash'),
              'target':('Widerstand','#ffd277','dot')}
    shown = go.Figure(fig)
    for (role,price),names in marks.items():
        label,color,dash = styles[role]
        text = f"{' + '.join(names)} · {label} {fmt(price)} {data['unit']}"
        shown.add_trace(go.Scatter(x=[x[-max(2,len(x)//4)],x[-1]],y=[price,price],
            xaxis='x',yaxis='y',mode='lines',line=dict(color=color,dash=dash,width=2.5),
            name=text,hovertemplate=text+'<extra></extra>',showlegend=True))
    return shown


def chart(st, fig, data, ccy):
    if not data['plans'] or not data['unit'] or data['unit'] != ccy:
        if data['plans']:
            st.caption('Tagesmarken ausgeblendet. Die Kurseinheit ist nicht eindeutig.')
        st.plotly_chart(fig,use_container_width=True)
        return

    @st.fragment
    def draw():
        options = (['Beide'] if len(data['plans'])>1 else []) + list(data['plans']) + ['Aus']
        choice = st.radio('Experimentelle Tagesmarken · '+data['day'],options,
                          horizontal=True,key='dy_chart_'+data['ticker'])
        st.plotly_chart(overlay(fig,data,choice),use_container_width=True)
        if choice!='Aus':
            st.caption('Türkis durchgezogen = Prüfmarke · Rosa gestrichelt = Strukturgrenze · Gelb gepunktet = Widerstand, sofern belegt. Es zählt der Tagesschluss, auch im Intraday-Chart.')
    draw()


def render(st, data):
    st.markdown('### Experimentelle Chancen · Kurzfrist und Swing')
    if data['warning']:
        st.warning(data['warning'])
    if data['error']:
        st.write('Nicht prüfbar · '+data['error'])
    else:
        st.caption(f"{data['ticker']} · Tagesschluss am {data['day']} bei {fmt(data['close'])} {data['unit']} · Die Zahl neben der Priorität zählt unabhängige Signalgruppen. Keine Einstiegsfreigabe.")
        rows = []
        for name,w in data['priorities'].items():
            plan = data['plans'].get(name,{})
            rows.append({'Horizont':name,'Priorität':weights.label(w) if plan else 'Kein Hinweis',
                'Prüfmarke':plan.get('entry'),'Abstand %':w['distance'] if plan else None,
                'Strukturgrenze':plan.get('stop'),'Widerstand':plan.get('target'),
                'CRV brutto':w['rr'],'Signale':', '.join(plan.get('signals',[]))})
        st.dataframe(pd.DataFrame(rows).round(4).apply(lambda col: col.map(lambda v: '–' if pd.isna(v) else str(v).replace('.',',') if isinstance(v,float) else str(v))),hide_index=True)
        st.caption('Je Gruppe zählt der stärkste Hinweis. Gemeinsame Marken verwenden die höchste Prüfmarke und die tiefste Strukturgrenze. Das CRV reicht bis zum nächsten belegten höheren Widerstand und bleibt ohne diesen offen. Kosten fehlen.')
        with st.expander('Einzelsignale und Datenprüfung'):
            for hit in data['hits']:
                st.write(f"{hit['kind']} · Kurzfrist {op.LIGHT[hit['short']]} · Swing {op.LIGHT[hit['swing']]} · {hit['why']}")
            st.caption('🟢 Zuerst prüfen · 🟡 Beobachten · ⚪ Außerhalb des Profils. Für die Signalbeschleunigung zählt der vorhandene Sofort-Score im Stil Ausgewogen. Bei abweichendem Analysepreis entfällt der Scorevergleich.')
            for note in data['notes']:
                st.write(note.replace('Vergleichsscan fehlt','Kein passender früherer oder aktueller Sofort-Score'))
    if data['book'] is not None:
        with st.expander('Erfolgskontrolle der Sofortanalyse'):
            @st.fragment
            def history():
                st.caption(f"{data['ticker']} · {data['horizon']} · Folgekurse kommen bei der nächsten Einzelanalyse im gleichen Analysezeitraum hinzu. Die Priorität enthält auch Tage ohne Signal. Einzelne Setups werden getrennt ausgewertet.")
                op.render_outcomes(st,data['book'],'single_dy','Aktie und Analysezeitraum der Sofortanalyse')
            history()
