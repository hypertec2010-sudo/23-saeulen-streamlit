"""Experimental daily signals for the individual analysis. No provider calls."""
from copy import deepcopy
import pandas as pd
from . import opportunities as op, live_priorities as live, radar_weighting as weights
from .chart_patterns import build_chart_patterns
from .risk_comparison import from_hits
from . import shared_live_score as shared, trading_scores as ts


def prepare(result, score, storage, *, capture=False, now=None, live_horizon=shared.SHORT):
    if now is None:
        now = pd.Timestamp.now(tz='UTC')
    ticker = str(result.get('ticker') or '').strip().upper()
    horizon = str(result.get('horizon_label') or 'unbekannt')
    profile = shared.profile(live_horizon)
    scope = ('single-dz', ticker, horizon, 'Charttechnik', profile)
    out = dict(profile=profile,ticker=ticker, horizon=horizon, plans={}, book=None, warning='', error='')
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
        row = {'Ticker':ticker, '__chart_patterns':p, op.KEY:op.evidence(result,p)}
        bars,_ = op.validated(row,now)
        price = op.num(result.get('price'))
        if price is not None and abs(price-bars[-1]['close']) > 1e-6 * price:
            score = None
        elif score is None:
            try:
                score = shared.local_score(result,profile)
            except Exception:
                score = None
        row['Live-Score'] = score
        row['__focus_zones'] = result.get('focus_zones_pkg')
        book = dict(book,scores={})
        if out['book'] is not None:
            try:
                history = shared.reference(storage,profile,[row],now,capture=capture,single=True)
                book['scores'] = {ticker:history.get(ticker,{})}
            except Exception:
                out['warning'] = 'Gemeinsamer Scoreverlauf nicht verfügbar. Signalbeschleunigung entfällt.'
        bars, score, hits, notes = op.inspect_row(row,book,now)
        from . import phase_one, phase_history
        out['phase']=phase_one.evaluate([row],now,phase_one.reference(storage),single=True).get(ticker,{})
        out['trading']=ts.calculate(row,bars,hits,book.get(ts.KEY))
        out.update(score=score,profile=profile,source=row.get('source','lokal berechnet' if score is not None else 'kein vergleichbarer Analysepreis oder Score'))
        out.update(from_hits(bars,hits), hits=hits, notes=notes, unit=p['currency'], close=bars[-1]['close'])
    except ValueError as exc:
        out['error'] = str(exc) or 'Tagesbasis nicht prüfbar.'
        return out
    except Exception:
        out['error'] = 'Tagesdaten oder Vergleichsverlauf nicht lesbar.'
        return out
    if out['book'] is not None:
        # Keep v30.21dy available, including follow-up prices, without importing
        # its differently calibrated scores into the new reference series.
        try:
            old_key, old = op.read(storage, ('single-dy',ticker,horizon,'Ausgewogen'), capture)
            if old['events'] or old.get(live.KEY):
                out['archive'] = old
                if capture:
                    updated = deepcopy(old)
                    market = op.market_for(ticker)
                    for group, price_only in (('events',False),(live.KEY,True)):
                        for event in updated.get(group,{}).values():
                            if event['ticker']==ticker and event['day']<out['day']:
                                op.follow(event,bars,market,price_only=price_only)
                    if updated != old and (not storage.save_namespace(old_key,updated) or storage.degraded):
                        raise ValueError('Archiv nicht gespeichert')
                    out['archive'] = updated
        except Exception:
            out['archive_warning'] = 'Der alte Verlauf aus v30.21dy ist nur eingeschränkt verfügbar.'
    if capture and out['book'] is not None:
        try:
            updated = deepcopy(book)
            updated.setdefault(live.KEY,{})
            op.record(updated,[row],now)
            if out.get('phase'):
                phase_history.capture(updated,[row],{ticker:out['phase']},now)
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
    if data.get('trading'):start+='Trading-Score '+ts.label(data['trading'],name)+' · '
    if data.get('phase'):
        from .phase_one import label
        x=data['phase']
        if x.get('phase'):start+=x['phase']+' · '
        if label(x)!='–':start+=label(x)+' · '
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
        score = '–' if data['score'] is None else fmt(data['score'])+'/100'
        st.write(f"Live-Score {score} · Charttechnik · {data['profile']} · {data['source']}")
        from . import phase_ui
        phase_ui.detail(st,data.get('phase'))
        phase_ui.outcomes(st,data.get('book'),'eh_single')
        ts.explain(st,data.get('trading'))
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
            st.caption('🟢 Zuerst prüfen · 🟡 Beobachten · ⚪ Außerhalb des Profils. Für die Signalbeschleunigung zählt der gemeinsame Live-Score aus Screener und Sofortanalyse im gewählten Live-Profil. Beide Signalhorizonte werden geprüft.')
            for note in data['notes']:
                st.write(note.replace('Vergleichsscan fehlt','Kein passender früherer oder aktueller Live-Score'))
    if data['book'] is not None:
        with st.expander('Erfolgskontrolle der Sofortanalyse'):
            @st.fragment
            def history():
                st.caption(f"{data['ticker']} · {data['horizon']} · {data.get('profile','')} · Folgekurse kommen bei der nächsten Einzelanalyse im gleichen Analysezeitraum und Live-Profil hinzu. Die Priorität enthält auch Tage ohne Signal. Einzelne Setups werden getrennt ausgewertet.")
                if data.get('archive_warning'):
                    st.caption(data['archive_warning'])
                archived = data.get('archive') and st.checkbox('Frühere Auswertung mit Score Ausgewogen anzeigen',key='dz_archive')
                if archived:
                    st.caption('Archiv v30.21dy · Nur Folgekurse werden ergänzt.')
                    op.render_outcomes(st,data['archive'],'dy_archive','früherer Sofortanalyse')
                else:
                    op.render_outcomes(st,data['book'],'single_dy','Aktie, Analysezeitraum und Live-Profil')
            history()
        @st.fragment
        def score_history():
            ts.outcomes(st,data['book'].get(ts.KEY),'ea_single')
        score_history()
