"""Rank closed-bar evidence and compare two shortlists on the same scan."""
from statistics import median
import pandas as pd
from . import opportunities as op

FIELDS = {'Kurzfrist': 'short', 'Swing': 'swing'}
LABELS = ('⚪ Nachrangig', '🟡 Beobachten', '🟡 Normal', '🟢 Erhöht', '🟢 Hoch', '🟣 Sehr hoch')
FAMILY = dict(zip(op.NAMES, op.ds.GROUPS))


def old_key(row, field):
    pairs = [(-hit[field], hit['dist']) for hit in row.get('signals', []) if field and hit[field]]
    return (*min(pairs, default=(0, 0)), -row['light_score'], row['ticker'])


def representatives(row, field):
    """One representative per group, specific to this horizon."""
    hits = [h for h in row.get('signals', []) if h[field] and h.get('kind') in FAMILY]
    best = {}
    for hit in sorted(hits, key=lambda x: (-x[field], x['dist'], x['kind'])):
        best.setdefault(FAMILY[hit['kind']], hit)
    return list(best.values())


def levels(reps):
    level = max((h['level'] for h in reps), default=None)
    floor = min((h['floor'] for h in reps), default=None)
    target = min((h['target'] for h in reps if h.get('target') is not None
                  and h['target'] > level), default=None)
    return level, floor, target


def assess(row, field):
    reps = representatives(row, field)
    count = len(reps)
    green = sum(h[field] == 2 for h in reps)
    tier = (5 if count >= 4 else 4 if count == 3 else 3 if count == 2 and green
            else 2 if green else 1 if count else 0)
    # Require room above the highest trigger. A lower intervening resistance
    # already reached by that trigger is not usable as a higher target.
    distance = max((h['dist'] for h in reps), default=0.)
    level, floor, target = levels(reps)
    room = 100*(target/level-1) if target is not None else None
    rr = (target-level)/(level-floor) if target is not None and level>floor else None
    return dict(count=count, tier=tier, green=green, groups=sorted(FAMILY[h["kind"]] for h in reps),
                distance=distance, room=room, rr=rr)


def key(row, field):
    if not field:
        return (-row['light_score'], row['ticker'])
    if any('kind' not in h for h in row.get('signals', [])):
        # Older hints without type information can only earn a single-signal tier.
        lamp, gap, score, ticker = old_key(row, field)
        return (lamp, -int(bool(lamp)), -int(lamp==-2), gap, True, 0, 0, score, ticker)
    w = row.get('weights', {}).get(field) or assess(row, field)
    # Unknown room remains missing in the UI. Prefer documented room on ties.
    return (-w['tier'], -w['count'], -w['green'], w['distance'],
            w['rr'] is None, -(w['rr'] or 0), -(w['room'] or 0),
            -row['light_score'], row['ticker'])


def label(w):
    return f"{LABELS[w['tier']]} · {w['count']}"


def update(book, lights, rows, limit, now):
    """Freeze paired model selections once per ticker/session, including non-finalists."""
    observations = book.setdefault('light_weight_dt', {})
    checked = {r['ticker']:r for r in lights if r.get('signal_checked')}
    for e in observations.values():
        ticker = e['ticker']
        if ticker in checked and '20' not in e['results'] and e['day'] < checked[ticker]['signal_day']:
            bars = rows[ticker]['__chart_patterns']['chart']
            op.follow(e, bars, op.market_for(ticker), price_only=True)
    slates = {}
    for field in FIELDS.values():
        old = sorted(lights, key=lambda r:old_key(r,field))[:limit]
        new = sorted(lights, key=lambda r:key(r,field))[:limit]
        slates[field] = ({r['ticker'] for r in old}, {r['ticker'] for r in new})
    for ticker, light in checked.items():
        day = light['signal_day']
        ident = ticker+'|'+day
        if ident in observations:
            continue
        close = rows[ticker]['__chart_patterns']['chart'][-1]['close']
        e = dict(ticker=ticker, day=day, close=close, seen=now.isoformat(), results={})
        for field,(old,new) in slates.items():
            w = light['weights'][field]
            e[field] = [w['tier'], w['count'], ticker in old, ticker in new]
        observations[ident] = e
    # Keep whole scan days so the tail of a ranked list is not favoured.
    if len(observations)>12000:
        days = sorted({e['day'] for e in observations.values()})
        while len(observations)>12000:
            oldest = days.pop(0)
            observations = {k:e for k,e in observations.items() if e['day']!=oldest}
        book['light_weight_dt'] = observations


def report(book, field, n, cost):
    buckets, models = {}, {'Bisherige Sortierung':[], 'Neue Sortierung':[],
                           'Nur bisher ausgewählt':[], 'Neu hinzugekommen':[]}
    details = []
    for e in book.get('light_weight_dt', {}).values():
        tier, count, old, new = e[field]
        change = e['results'].get(str(n))
        net = None if change is None else change-cost/100
        buckets.setdefault((tier,count),[]).append(net)
        if old: models['Bisherige Sortierung'].append(net)
        if new: models['Neue Sortierung'].append(net)
        if old != new: models['Neu hinzugekommen' if new else 'Nur bisher ausgewählt'].append(net)
        details.append({'Basis':e['day'],'Ticker':e['ticker'],'Priorität':LABELS[tier],
                        'Signalarten':count,'Bisher':old,'Neu':new,'Netto %':net})
    def stats(values):
        ready = [v for v in values if v is not None]
        return {'Erfasst':len(values), 'Auswertbar':len(ready),
                'Median netto %':median(ready) if ready else None,
                'Positiv %':100*sum(v>0 for v in ready)/len(ready) if ready else None}
    grouped = [{'Priorität':LABELS[t], 'Signalarten':c, **stats(buckets[t,c])}
               for t,c in sorted(buckets, reverse=True)]
    return grouped, [{'Vorauswahl':k,**stats(v)} for k,v in models.items()], details


def render(st, book, profile):
    if not book.get('light_weight_dt'):
        return
    if not st.checkbox('Erfolgskontrolle der Radar-Light-Gewichtung anzeigen', key='dt_show'):
        return
    horizon = st.radio('Vorauswahl vergleichen',list(FIELDS),index=int(profile=='Swing'),
                       horizontal=True,key='dt_compare')
    n = st.session_state.get('dr_n',5)
    cost = st.session_state.get('dr_cost',10)
    st.caption(f'{n} Handelstage ab Hinweisschluss · {cost} Basispunkte Modellkosten. Ein Eintrag je Aktie und Handelstag, auch außerhalb der Vollanalyse. Fehlende Folgekurse bleiben offen.')
    grouped, models, detail = report(book,FIELDS[horizon],n,cost)
    st.dataframe(pd.DataFrame(grouped).round(2),hide_index=True)
    st.caption('Beide Sortierungen werden für denselben Vorscan und dieselbe Platzzahl simuliert. Nur prüfbare Werte fließen ein. Die letzten zwei Zeilen zeigen ausgetauschte Aktien. Die Auswertung misst Kursänderungen, keine ausgeführten Trades.')
    st.dataframe(pd.DataFrame(models).round(2),hide_index=True)
    if st.checkbox('Auswahl je Aktie und Tag anzeigen',key='dt_details'):
        table = pd.DataFrame(detail).sort_values(['Basis','Ticker'],ascending=[False,True])
        st.dataframe(table.round(3),hide_index=True)
        st.download_button('Vergleich als CSV',table.to_csv(index=False).encode('utf-8-sig'),
                           file_name=f'Radar_{horizon}_{n}T.csv',key='dt_export')
