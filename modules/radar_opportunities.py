"""Radar-Light adapter. Only consumes supplied bars and cached reference data."""
from copy import deepcopy
import pandas as pd
from . import opportunities as op
from . import radar_weighting as weights, trading_scores as ts
from .chart_patterns import build_chart_patterns

from .radar_combined import COMBINED, shortlist

PROFILES = {COMBINED: None, 'Klassisch': None, 'Kurzfrist': 'short', 'Swing': 'swing', 'Kurzfrist-Score':'short', 'Swing-Score':'swing'}


def scope(universe, style, digest):
    # All horizons inspect the same pool. Never mix live and light scores.
    return ('radar-light-dr', universe, style, digest)


def priority(light, profile):
    tie=weights.key(light, PROFILES[profile])
    if profile.endswith('-Score'):
        value=light.get('trading',{}).get(profile.split('-')[0])
        return (value is None,-(value or 0),tie)
    return tie


class LightScan:
    def __init__(self, storage, identity, cached_index):
        self.storage, self.identity = storage, identity
        self.cached_index = cached_index
        self.rows, self.indices = {}, {}
        try:
            self.key, book = op.read(storage, identity, True)
            self.book = deepcopy(book)
        except Exception:
            self.key, self.book = None, dict(scores={}, events={})

    def reference(self, ticker, market, day, now):
        if not self.cached_index:
            return '', {}
        try:
            symbol, frame = self.cached_index(ticker)
            if frame is None:
                return '', {}
            if symbol not in self.indices:
                stamp = pd.Timestamp(frame.attrs['chsm_history']['fetched_at'])
                self.indices[symbol] = stamp, op.benchmark(op.daily_frame(frame, market))
            stamp, values = self.indices[symbol]
            close = op.bounds(pd.Timestamp(day).date(), market)[1]
            if close + pd.Timedelta(minutes=30) <= stamp <= now:
                return symbol, values
        except Exception:
            pass  # An unavailable reference must not suppress the other four rules.
        return '', {}

    def add(self, light, frame, style, now):
        from .candidate_radar import build_light_candidate
        ticker = light['ticker']
        light.update(signals=[], signal_notes=[], signal_day='', signal_checked=False)
        try:
            meta = frame.attrs.get('chsm_history') or {}
            result = dict(ticker=ticker, df=frame, history_metadata=meta)
            package = build_chart_patterns(result, now=now)
            # Reuse the same daily evidence in the dashboard, even outside the shortlist.
            # Only active formations need the 180 candles for the detail chart.
            active = any(p['phase'] in ('forming','confirmed') for p in package['patterns'])
            light['chart_patterns'] = package if active else dict(package, chart=[])
            if not meta.get('fetched_at'):
                raise ValueError('Abrufzeit fehlt')
            if not package['available']:
                light['signal_notes'] = [package['reason']]
                return
            day, market = package['basis_date'], package['market']
            light.update(signal_day=day, signal_unit=package['currency'])
            data = op.daily_frame(frame, market)
            closed = data.loc[data.index.date <= pd.Timestamp(day).date()]
            score = build_light_candidate(closed, ticker=ticker, style=style)['light_score']
            index, bench = self.reference(ticker, market, day, now)
            extra = op.evidence(dict(result, benchmark_symbol=index, _benchmark_dq=bench), package)
            self.rows[ticker] = {'Ticker': ticker, 'Radar-Light-Score': score, op.KEY: extra,
                                 '__chart_patterns': package}
        except ValueError as exc:
            light['signal_notes'] = [str(exc)[:180]]
        except Exception:
            light['signal_notes'] = ['Tagesbasis nicht prüfbar']

    def rank(self, lights, profile, now, limit=15):
        now = pd.Timestamp(now)
        for light in lights:
            row = self.rows.get(light['ticker'])
            if row is None:
                continue
            try:
                bars, score, hits, notes = op.inspect_row(row, self.book, now)
                light['trading']=ts.calculate(row,bars,hits,self.book.get(ts.KEY))
                light.update(signals=hits, signal_checked=True, signal_notes=notes,
                             signal_score=score)
            except ValueError as exc:
                light['signal_notes'] = [str(exc)[:180]]
            except Exception:
                light['signal_notes'] = ['Signalprüfung nicht verfügbar']
        for light in lights:
            light['weights'] = {field:weights.assess(light,field) for field in weights.FIELDS.values()}
        from . import phase_one
        self.known=phase_one.reference(self.storage)
        self.source=str(self.identity[1]) if len(self.identity)>1 else 'Radar'
        self.items=phase_one.evaluate(self.rows.values(),now,self.known,self.source)
        for light in lights:
            light['phase_one']=self.items.get(light['ticker'],{})
        self.original_book = deepcopy(self.book)
        self.lights = lights
        self.asof = now
        if profile == COMBINED:
            return shortlist(lights,limit)
        return sorted(lights, key=lambda item: priority(item, profile))

    def enrich(self, ranked, records, finals):
        # Reuse existing finalist metadata after selection, never fetch a comparison.
        from . import phase_one
        self.finals={r['ticker']:{h:r['trading'].get(h) for h in ts.W} for r in finals if r.get('trading')}
        self.phase_rows={t:{**r,op.KEY:dict(r[op.KEY])} for t,r in self.rows.items()}
        for t,record in records.items():
            if t not in self.phase_rows:continue
            extra=record.get(op.KEY,{})
            target=self.phase_rows[t][op.KEY]
            if extra.get('date')!=target.get('date'):continue
            if t in self.finals:
                self.phase_rows[t]['_simulation_ej']=record.get('_simulation_ej')
            self.phase_rows[t]['_full_kinds_ei']=record.get('_full_kinds_ei',[])
            if extra.get('etf_closes'):
                target.update(etf=extra.get('etf'),etf_closes=extra['etf_closes'])
            if extra.get('sector'):target['sector']=extra['sector']
            if extra.get('bench') and not target.get('bench'):
                target.update(index=extra.get('index'),bench=extra['bench'])
        new=phase_one.evaluate(self.phase_rows.values(),self.asof,self.known,self.source)
        for light in ranked:
            light['phase_before']=self.items.get(light['ticker'],{})
            light['phase_one']=new.get(light['ticker'],{})
        self.before=self.items
        self.items=new

    def commit(self, limit):
        if not self.key:
            return False
        try:
            key, book = op.read(self.storage, self.identity, True)
            if key != self.key or book != self.original_book:
                return False
            weights.update(self.book, self.lights, self.rows, limit, self.asof)
            op.record(self.book, self.rows.values(), self.asof)
            from . import phase_history,phase_one
            phase_history.capture(self.book,getattr(self,'phase_rows',self.rows).values(),self.items,
                                  self.asof,getattr(self,'finals',{}),before=getattr(self,'before',{}))
            saved=bool(self.storage.save_namespace(key, self.book) and not self.storage.degraded)
            if saved:phase_one.share(self.storage,self.items,self.source)
            return saved
        except Exception:
            return False


def tables(payload, now, fresh):
    selected = set(payload['preselected_symbols'])
    results = {r['ticker']: r for r in payload['rows']}
    hits, checks = [], []
    for rank, light in enumerate(payload['preselection'], 1):
        t, day = light['ticker'], light['signal_day']
        try:
            current = fresh and day == op.completed_day(pd.Timestamp(now), op.market_for(t)).isoformat()
        except Exception:
            current = False
        state = ('nicht prüfbar' if not light['signal_checked'] else
                 'aktuell' if current else 'historisch')
        priorities = {}
        for horizon,field in weights.FIELDS.items():
            w = light.get('weights',{}).get(field)
            if w:
                priorities['Priorität '+horizon] = weights.label(w) if current and light['signal_checked'] else '–'
        for name in ts.W:
            priorities[name+'-Score']=ts.label(light.get('trading'),name) if current else '–'
        checks.append({'Ticker': t, 'Vorauswahl':light.get('selection_reason') or '–', **priorities, 'Basis': day, 'Stand': state,
                       'Light-Score (Schluss)': light.get('signal_score'),
                       'Details': ' · '.join(light['signal_notes']) or 'Geprüft'})
        for horizon,field in weights.FIELDS.items():
            w = light.get('weights',{}).get(field)
            if w and w['count']:
                checks[-1].update({horizon+' Gruppen':', '.join(w['groups']),
                                   horizon+' Abstand %':round(w['distance'],3),
                                   horizon+' Spielraum %':round(w['room'],3) if w['room'] is not None else None,
                                   horizon+' CRV':round(w['rr'],3) if w['rr'] is not None else None})
        full = results.get(t)
        status = ('Nur Vorscan' if t not in selected else 'Fehlgeschlagen' if not full
                  else 'Gesperrt' if full.get('gates') else full.get('status') or 'Geprüft')
        for h in light['signals']:
            hits.append({'Light-Rang': rank, 'Ticker': t, **priorities, 'Setup': h['kind'],
                         'Kurzfrist': op.LIGHT[h['short']] if current else '–',
                         'Swing': op.LIGHT[h['swing']] if current else '–',
                         'Abstand %': h['dist'], 'Prüfmarke': h['level'],
                         'Vollanalyse': status if current else 'Historisch', 'Stand': state, 'Basis': day,
                         'Strukturgrenze': h['floor'], 'Einheit': light['signal_unit'],
                         'Widerstand': h['target'], 'Modell-CRV': h['crv'], 'Grund': h['why']})
    return hits, checks


def render(st, storage, payload, now, fresh):
    hits, checks = tables(payload, now, fresh)
    with st.expander(f"Kurzfrist- & Swing-Chancen · Radar-Light · {len(hits)} Hinweise", expanded=True):
        st.caption(f"Vorauswahl {payload['light_profile']} · {sum(c['Stand']=='aktuell' for c in checks)} von {len(checks)} Vorscan-Werten aktuell prüfbar. 🟢 zuerst prüfen · 🟡 beobachten · ⚪ außerhalb des Zeithorizonts. Historische Hinweise ohne Ampel.")
        st.caption('Priorität je Aktie · Zahl der unterschiedlichen Signalarten im jeweiligen Zeitraum. 🟣 ab vier, 🟢 ab drei oder bei zwei mit Grün, 🟡 sonstige Hinweise. Einzelampeln gelten für das jeweilige Setup. Der Filter ändert die Vorauswahl nicht.')
        if hits:
            horizon = st.radio('Hinweise filtern · ohne neuen Scan', ['Alle', 'Kurzfrist', 'Swing'],
                               horizontal=True, key='dr_filter')
            visible = [h for h in hits if horizon == 'Alle' or h[horizon] in ('🟢', '🟡')]
            if visible:
                op.highlight_combinations(st,visible)
                st.dataframe(pd.DataFrame(visible).round(4), hide_index=True)
            else:
                st.info('Keine aktuellen Hinweise für diesen Zeitraum.')
            st.caption('Auf einen Tagesschluss über der Prüfmarke achten. Ein vorheriger Schluss unter der Strukturgrenze verwirft den Hinweis. Modell-CRV bis zum nächsten belegten lokalen Hoch ohne Kosten. Die Vollanalyse prüft Sperren separat. Kein Kaufsignal.')
        else:
            st.info('Keine Hinweise im Vorscan. Fehlende Vergleichsdaten stehen in der Datenprüfung.')
        st.caption('Experimentell · Kurzfrist bis 2 % und eine durchschnittliche Tagesspanne (ATR14) zur Prüfmarke, Swing bis 5 % und zwei ATR. Signalbeschleunigung vergleicht den Radar-Light-Score abgeschlossener Tage. Relative Stärke benötigt bereits zwischengespeicherte Indexdaten.')
        if st.checkbox('Datenprüfung für Radar-Light', key='dr_checks'):
            st.write(op.ds.HELP)
            st.caption('Bei Gleichstand zählen mehr Gruppen, mehr grüne Gruppen, geringerer Abstand, höheres belegtes CRV, größerer Spielraum und Light-Score. Für die Gruppe gelten die höchste Prüfmarke und die tiefste Strukturgrenze. Fehlende Widerstände bleiben offen.')
            st.dataframe(pd.DataFrame(checks), hide_index=True)
        if not payload.get('signals_saved'):
            st.warning('Dieser Scan wurde nicht sicher im Chancenprotokoll gespeichert.')
        try:
            _, book = op.read(storage, scope(payload['universe'], payload['style'], payload['symbols_hash']))
        except Exception:
            st.warning('Erfolgskontrolle derzeit nicht lesbar.')
            return
        op.render_outcomes(st, book, 'dr', 'Radar-Liste und Suchprofil über alle drei Vorauswahlmodi')
        weights.render(st,book,payload['light_profile'])
