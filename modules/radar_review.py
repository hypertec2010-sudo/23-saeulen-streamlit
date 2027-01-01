"""Read-only radar overview and descriptive comparisons of stored score observations."""
from collections import Counter, defaultdict
from datetime import date
from math import isfinite
from statistics import median

import pandas as pd

from . import radar_dashboard as dashboard, radar_scores, trading_scores as ts
from .pattern_relevance import assess

DAYS = {'Kurzfrist': 5, 'Swing': 10}


def valid(x):
    return type(x) in (float, int) and isfinite(x)


def overview(payload, rows, now, fresh):
    out = {}
    for name, mode in zip(DAYS, dashboard.LISTS[1:3]):
        ranked = dashboard.rank(payload, rows, now, fresh, mode)
        current = [r for r in ranked if valid(r['score'].get(name)) and not r['failed']]
        worthy = [r['ticker'] for r in current if r['lamp'].startswith(('🟢','🟣'))]
        strong = [r for r in current if r['score'][name] >= 75]
        out[name] = dict(count=len(current), top=max((r['score'][name] for r in current), default=None),
            watch=sum(r['score'][name]>=60 for r in current), strong=len(strong), worthy=worthy,
            partial=sum(r['score']['coverage'][name]<100 for r in current),
            delta=sum(valid(r['score'].get('delta',{}).get(name)) for r in current),
            reasons=Counter(r['note'] for r in strong if r['ticker'] not in worthy).most_common(2),
            blocked=sum(r['lamp'].startswith('🔴') for r in strong),
            turns=[r['ticker'] for r in current if r['lamp'].startswith('🔵')],
            missing=[(label,sum(len(parts)>i and parts[i] is None for parts in
                      (r['score']['parts'][name] for r in current)))
                      for i,label in [(4,'Volumen'),(7,'Indexvergleich')]])
    counts = defaultdict(set)
    for row in payload.get('preselection', []):
        e = row.get('chart_patterns') or {}
        if not fresh or not e.get('available') or e.get('stale'):
            continue
        t = row['ticker']
        try:
            expected = radar_scores.op.completed_day(pd.Timestamp(now), radar_scores.op.market_for(t)).isoformat()
        except (ValueError, KeyError, TypeError):
            continue
        if e.get('basis_date') != expected:
            continue
        counts['checked'].add(t)
        for p in e['patterns']:
            if p.get('phase') not in ('forming','confirmed'):
                continue
            if any(assess(e,p,h)['eligible'] for h in ('Kurzfristig','Swing')):
                counts[p['phase']].add(t)
                counts[p['direction']].add(t)
    return out, counts


def render_summary(st, payload, rows, now, fresh):
    total = payload.get('light_requested',len(payload.get('preselection',[])))
    st.markdown(f"#### {payload['universe']} · Gesamtüberblick über {total} Werte")
    if not fresh:
        st.caption('Der Scan ist historisch. Eine aktuelle Einordnung ist nicht möglich.')
        return
    data, patterns = overview(payload, rows, now, fresh)
    xetra = [r for r in payload['preselection'] if r['ticker'].endswith('.DE')]
    if xetra:
        try:
            expected = radar_scores.op.completed_day(pd.Timestamp(now), 'XETRA').isoformat()
        except ValueError as exc:
            st.warning(str(exc))
        else:
            dates = Counter((r.get('chart_patterns') or {}).get('basis_date') or 'ohne Datum' for r in xetra)
            st.caption(f"Xetra · letzter abgeschlossener Handelstag nach Datenpuffer {expected} · "
                       f"{dates[expected]} von {len(xetra)} mit passender Tagesbasis.")
            if dates[expected] != len(xetra):
                st.caption('Abweichende Tagesbasis · '+', '.join(f'{n}× {d}' for d,n in dates.most_common(5) if d!=expected))
    for col,(name,r) in zip(st.columns(2),data.items()):
        if not r['count']:
            col.write(f"⚫ **{name}** · Kein aktueller Score")
            continue
        if r['worthy']:
            label = f"🟢 {len(r['worthy'])} zuerst prüfen · " + ', '.join(r['worthy'][:3])
        elif r['strong']:
            label = f"🟡 {r['strong']} ab 75, keine grüne oder violette Chance"
        elif r['watch']:
            label = '🟡 Beobachten · kein Score ab 75'
        else:
            label = '⚪ Kein Score ab 60'
        col.markdown(f"**{name}** · {label}")
        col.caption(f"{r['count']}/{total} bewertet · höchster Score {r['top']} · ab 60 insgesamt {r['watch']} · ab 75 insgesamt {r['strong']} · davon gesperrt {r['blocked']}")
        if r['reasons']:
            col.caption('Ab 75 ohne Grün oder Violett · ' + ' · '.join(f'{n}× {reason}' for reason,n in r['reasons']))
    turns = data['Kurzfrist']['turns']
    if data['Kurzfrist']['count']:
        st.write(f"🔵 Frühe Drehversuche · {len(turns)}" + (' · '+', '.join(turns[:4]) if turns else ''))
    if patterns['checked']:
        st.caption(f"Nahe Chartmuster bei {len(patterns['checked'])} geprüften Aktien · {len(patterns['forming'])} mit entstehendem, {len(patterns['confirmed'])} mit bestätigtem Muster · {len(patterns[1])} bullisch, {len(patterns[-1])} bärisch. Je Gruppe einmal pro Aktie, Überschneidungen möglich.")
    else:
        st.caption('Keine aktuellen Musterbelege zur Prüfung verfügbar.')
    for name,r in data.items():
        missing = ', '.join(f'{k} fehlt bei {n}' for k,n in r['missing'] if n)
        if r['count'] and (r['partial'] or r['delta']<r['count']):
            st.caption(f"{name} · {r['partial']} Teilbewertungen (*) · {r['count']-r['delta']} ohne früheren Vergleich (Δ –)" + (' · '+missing if missing else ''))
    st.caption('Gesamte Liste vor Filtern. Vollanalyse hat Vorrang. Die Punktzahlen zeigen technische Stärke, die Chancenampel berücksichtigt auch Sperren, Einstieg und CRV.')


def compare(history, name, threshold, days, cost):
    """Match adjacent bands within observation date and identical score coverage."""
    groups = defaultdict(lambda: [[],[]])
    seen = set()
    total = above = complete = errors = 0
    for e in history.values():
        score = e.get(name)
        if not valid(score) or not 0 <= score <= 100 or not e.get('ticker'):
            continue
        try:
            day = date.fromisoformat(e['day'])
        except (ValueError, KeyError, TypeError):
            continue
        key = (day,e['ticker'])
        if key in seen:
            continue
        seen.add(key)
        total += 1
        above += score >= threshold
        if e.get('error'):
            errors += 1
            continue
        result = e.get('results',{}).get(str(days))
        if not valid(result):
            continue
        complete += 1
        low = e.get('low',{}).get(str(days))
        coverage = e.get('coverage',{}).get(name)
        if not (valid(low) and valid(coverage) and 85 <= coverage <= 100):
            continue
        if threshold-10 <= score < threshold+10:
            groups[day,coverage][int(score>=threshold)].append((result-cost/100,min(low,0),e['ticker']))
    paired = {k:v for k,v in groups.items() if all(v)}
    dates = {k[0] for k in paired}
    stats = []
    for side in (0,1):
        pool = [item for pair in paired.values() for item in pair[side]]
        # Equal weight per scan day so large lists do not dominate.
        daily = defaultdict(list)
        for (day,_),pair in paired.items():
            items = pair[side]
            daily[day].append((median(x[0] for x in items),
                               100*sum(x[0]>0 for x in items)/len(items),
                               median(x[1] for x in items)))
        metrics = [median(median(x[i] for x in samples) for samples in daily.values())
                   if daily else None for i in range(3)]
        stats.append(dict(n=len(pool), tickers=len({x[2] for x in pool}),
                          net=metrics[0],positive=metrics[1],low=metrics[2]))
    a,b = stats
    if len(dates)<10 or any(s['n']<30 or s['tickers']<5 for s in stats):
        verdict = 'Zu wenig vergleichbare Daten'
    elif a['net']>0 and all(a[k]>=b[k] for k in ('net','positive','low')):
        verdict = 'Möglicherweise zu streng'
    elif b['net']>a['net'] and b['positive']>=a['positive'] and b['low']>=a['low']:
        verdict = 'Obere Gruppe stärker'
    else:
        verdict = 'Kein eindeutiger Unterschied'
    return dict(total=total,above=above,complete=complete,errors=errors,days=len(dates),
                stats=stats,verdict=verdict)


def render_check(st, history, stage):
    st.markdown('#### Sind die Schwellen von 60 und 75 Punkten zu streng?')
    st.caption('Radar-Light zeigt die Breite der Liste. Die Vollanalyse enthält nur vorausgewählte Aktien. Beide Stufen werden getrennt ausgewertet.')
    if not history:
        st.info('Noch keine gespeicherten Scores für diese Auswahl.')
        return
    cost = st.number_input('Modellkosten für den Schwellenvergleich in Basispunkten',min_value=0,value=10,key='ee_cost')
    table = []
    for name,col in zip(DAYS,st.columns(2)):
        days = col.selectbox(name+' · Handelstage',radar_scores.op.DAYS,
                             index=radar_scores.op.DAYS.index(DAYS[name]),key='ee_'+name)
        for cut in (60,75):
            r = compare(history,name,cut,days,cost)
            if cut==60:
                col.caption(f"{r['total']} erfasst · {r['complete']} mit Folgerendite · {r['errors']} fehlerhaft · {r['total']-r['complete']-r['errors']} offen")
            col.write(f"**Ab {cut} · {r['above']}/{r['total']}** — {r['verdict']}")
            for start,s in zip((cut-10,cut),r['stats']):
                table.append({'Horizont':name,'Schwelle':cut,'Punkte':f'{start}–{start+9}',
                    'Vergleichstage':r['days'],'Fälle':s['n'],'Aktien':s['tickers'],
                    'Netto %':s['net'],'Positiv %':s['positive'],'Rückgang %':s['low'],
                    'Einordnung':r['verdict'],'Handelstage':days,'Kosten bp':cost,
                    'Erfasst insgesamt':r['total'],'Ab Schwelle':r['above'],'Stufe':stage})
    df = pd.DataFrame(table).round(2)
    st.dataframe(df,hide_index=True)
    st.download_button('Schwellenvergleich als CSV',df.to_csv(index=False,sep=';',decimal=',').encode('utf-8-sig'),
                       file_name='Radar_'+stage+'.csv',mime='text/csv',key='ee_csv')
    st.caption('Die Häufigkeit ab Schwelle enthält auch offene Fälle und Teilbewertungen. Die Prüfung vergleicht Scores unabhängig von Einstiegssperren. Für Grün braucht die Vollanalyse unter anderem 100 % Abdeckung.')
    st.caption('Erster Score je Aktie und Handelstag. Nur Paare von Gruppen mit gleichem Starttag und gleicher Datenabdeckung, gültiger Folgerendite und Tief. Netto vom Schluss zum Folgeschluss nach Modellkosten, Rückgang bis zum tiefsten Folgetief. Je Gruppe Medianrendite, positiver Anteil und medianer Rückgang, dann Median pro Tag und über die Tage.')
    st.caption('Explorative Mindestbasis je Seite · 30 Fälle, 5 Aktien und 10 gemeinsame Starttage. „Möglicherweise zu streng“ gilt bei positivem Netto der unteren Gruppe und mindestens gleich guten Werten in allen drei Spalten. Zeiträume können sich überschneiden. Keine simulierten Trades oder automatische Änderung der Schwellen.')
