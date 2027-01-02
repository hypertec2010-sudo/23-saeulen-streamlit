"""Read-only comparisons. Never reconstruct lost scores or select on forward returns."""
from collections import defaultdict
from statistics import mean, median
import pandas as pd
from . import opportunities as op
from .phase_one import MIN_LIST, KEY

CACHE = 'chart_twins_ei'


def vector(bars, volume, i):
    window = bars[i-19:i+1]
    close = bars[i]['close']
    hi = max(b['high'] for b in window)
    lo = min(b['low'] for b in window)
    v = [op.num(volume.get(b['date'])) for b in window]
    ratio = 4*sum(v[-5:])/sum(v) if all(x and x > 0 for x in v) else None
    return [round(x, 4) if x is not None else None for x in (
        100*(close/bars[i-5]['close']-1), 100*(close/bars[i-20]['close']-1),
        100*(20*close/sum(b['close'] for b in window)-1),
        100*mean((b['high']-b['low'])/b['close'] for b in window),
        (close-lo)/(hi-lo) if hi > lo else .5, ratio)]


def distance(a, b):
    # Dimensionless tolerances fixed before observing the outcome.
    terms = [abs(x-y)/s for x,y,s in zip(a,b,(4,9,4,1.5,.30,.5))
             if x is not None and y is not None]
    return sum(terms)/len(terms) if len(terms)>=5 and max(terms)<=2 else float('inf')


def chart(x):
    bars = x['bars']
    last = len(bars)-1
    current = vector(bars,x['vol'],last)
    dates = [pd.Timestamp(b['date']).date() for b in bars]
    gaps = [0]
    for a,b in zip(dates, dates[1:]):
        try:
            gap = op._session_gap(a,b,x['market'])
        except (ValueError,TypeError,OverflowError):
            gap = True
        gaps.append(gaps[-1] + int(gap))
    ranked = []
    for i in range(20,last-1):
        if gaps[i]!=gaps[i-20]:
            continue
        d = distance(current,vector(bars,x['vol'],i))
        if d<=.75:
            ranked.append((d,-i))
    ranked.sort()
    out = {}
    for n in op.DAYS:
        picked = []
        for d,neg in ranked:
            i = -neg
            if i+n>=last or gaps[i+n]!=gaps[i] or any(abs(i-j)<n for j in picked):
                continue
            picked.append(i)
            if len(picked)==10:
                break
        out[str(n)] = [[bars[i]['date'],bars[i+n]['date'],
                        round(100*(bars[i+n]['close']/bars[i]['close']-1),6)] for i in picked]
    return current, out


def valid(e,k):
    return not e.get('error') and k in e['results'] and e['end'].get(k,'')>e['day'] and op.num(e['results'][k]) is not None


def twins(history, target, n, horizon, full=False):
    k = str(n)
    field = 'full' if full else 'scores'
    tags = 'full_tags' if full else 'tags'
    def features(e):
        return {s for s in e[tags] if s!='Alle' and not s.startswith('Phase · ')}
    def phase(e):
        return {s for s in e[tags] if s.startswith('Phase · ')}
    score = (target.get(field) or {}).get(horizon)
    if score is None or not target.get('vector'):
        return []
    matches = []
    for e in history.values():
        if e['market']!=target['market'] or not valid(e,k) or e['end'][k]>=target['day']:
            continue
        old = (e.get(field) or {}).get(horizon)
        if old is None or abs(old-score)>10 or not e.get('vector') or phase(e)!=phase(target):
            continue
        common = features(e) & features(target)
        d = distance(target['vector'],e['vector'])
        if common and d<=.75:
            matches.append((d+abs(old-score)/20,e['day'],e['ticker'],old,sorted(common),e))
    chosen = []
    for item in sorted(matches,key=lambda r:r[:3]):
        _,day,t,old,common,e = item
        if any(t==p['Aktie'] and day<p['Ende'] and p['Start']<e['end'][k] for p in chosen):
            continue
        chosen.append({'Aktie':t,'Start':day,'Ende':e['end'][k],'Score':old,
                       'Gemeinsam':', '.join(common),'Brutto %':e['results'][k]})
        if len(chosen)==20:
            break
    return chosen


def stats(values, cost):
    net = [v-cost/100 for v in values]
    wins = [v for v in net if v>0]
    losses = [v for v in net if v<0]
    return {'N':len(net),'Positiv %':100*len(wins)/len(net) if net else None,
            'Ø Gewinn %':mean(wins) if wins else None,'Ø Verlust %':mean(losses) if losses else None,
            'Erwartungswert %':mean(net) if net else None,'Median %':median(net) if net else None,
            'Stichprobe':'offen' if not net else 'klein' if len(net)<30 else 'ab 30'}


def compare(history, n, cost, full=False):
    k = str(n)
    pools = defaultdict(list)
    for e in history.values():
        pools[e['market'],e['day']].append(e)
    groups = defaultdict(list)
    for (market,day),pool in pools.items():
        rows = [e for e in pool if not full or e.get('full') is not None]
        if not rows:
            continue
        complete = (len(pool)>=MIN_LIST and all(e['size']==len(pool) and valid(e,k) for e in pool)
                    and len({e['end'][k] for e in pool})==1)
        hold = mean(e['results'][k] for e in pool) if complete else None
        green = [e['results'][k] for e in pool if e.get('green')] if complete and all(
            e.get('green') is not None for e in pool) else []
        field = 'full' if full else 'scores'
        top = {}
        for h in ('Kurzfrist','Swing'):
            ranked = sorted((e for e in rows if e[field].get(h) is not None),
                            key=lambda e:(-e[field][h],e['ticker']))
            if len(ranked)>5:
                top[h] = {e['ticker'] for e in ranked[:5]}
        for e in rows:
            tags = list(e['full_tags' if full else 'tags'])
            if e.get('green'):
                tags.append('Hauptampel grün')
            for h,score in e[field].items():
                if score is None or h not in ('Kurzfrist','Swing'):
                    continue
                if e['ticker'] in top.get(h,()):
                    tags.append('Top 5 '+h)
                lower = max(b for b in (0,30,45,60,75,85) if b<=score)
                tags.append(h+' '+{0:'0–29',30:'30–44',45:'45–59',60:'60–74',75:'75–84',85:'85–100'}[lower])
            for tag in set(tags):
                groups[market,tag].append((e,hold,mean(green) if green else None))
    result = []
    for (market,tag),group in sorted(groups.items()):
        done = [(e,a,b) for e,a,b in group if valid(e,k)]
        r = {'Markt':market,'Gruppe':tag,**stats([e['results'][k] for e,_,_ in done],cost),
             'Offen / ungültig':len(group)-len(done),'Starttage':len({e['day'] for e,_,_ in done})}
        for name,ref in [('Index',lambda e,a,b:e['benchmark'].get(k)),
                         ('Sektor-ETF',lambda e,a,b:e.get('sector_returns',{}).get(k)),
                         ('Halten',lambda e,a,b:a),('Grün',lambda e,a,b:b)]:
            paired = [(e['results'][k],ref(e,a,b)) for e,a,b in done]
            diff = [v-cost/100-b for v,b in paired if b is not None]
            r[name+' PP'] = mean(diff) if diff else None
            r[name+' N'] = len(diff)
        r['Referenzen'] = ', '.join(sorted({s for e,_,_ in done for s in
            (e['index'] if k in e['benchmark'] else '',e.get('etf') if k in e.get('sector_returns',{}) else '') if s}))
        result.append(r)
    return result


def render(st,book,key,full=False):
    history=(book or {}).get(KEY,{})
    with st.expander('Setup-Zwillinge · Erwartungswert und Benchmark-Vergleich'):
        if not history:
            st.caption('Beginnt mit dem nächsten gespeicherten Scan.')
            return
        n=st.selectbox('Handelstage nach Beobachtung',list(op.DAYS),index=2,key=key+'_ei_n')
        cost=st.number_input('Gesamtkosten der Auswahl in Basispunkten',min_value=0,value=10,key=key+'_ei_bp')
        st.caption('Ab dem ersten beobachteten Tagesschluss. 10 Basispunkte entsprechen 0,10 %. Keine simulierten Ein- und Ausstiege.')
        if st.toggle('Historische Zwillinge untersuchen',key=key+'_ei_show'):
            latest={}
            for e in history.values():
                if full and e.get('full') is None:
                    continue
                if e['ticker'] not in latest or latest[e['ticker']]['day']<e['day']:
                    latest[e['ticker']]=e
            if latest:
                t=st.selectbox('Aktie im gespeicherten Verlauf',sorted(latest),key=key+'_ei_t')
                target=latest[t]
                h=st.radio('Score für den Vergleich',['Kurzfrist','Swing'],horizontal=True,key=key+'_ei_h')
                score=target['full' if full else 'scores'].get(h)
                st.write(f"**{t} · letzter gespeicherter Stand {target['day']}** · {h} {score if score is not None else 'offen'}")
                st.caption(' · '.join(target['full_tags' if full else 'tags'][1:]) or 'Keine besonderen Signale erfasst.')
                found=twins(history,target,n,h,full)
                cached=book.get(CACHE,{}).get(t,{})
                candles=cached.get('matches',{}).get(str(n),[]) if cached.get('day')==target['day'] else []
                for name,rows in [('Protokollierte Setup-Zwillinge',found),
                                  ('Ähnliche Kursverläufe derselben Aktie',[{'Start':a,'Ende':b,'Brutto %':v} for a,b,v in candles])]:
                    st.markdown('**'+name+'**')
                    if not rows:
                        st.caption('Keine passenden abgeschlossenen Vergleiche. Frühere Scans ohne Merkmale bleiben außen vor.')
                        continue
                    summary=stats([r['Brutto %'] for r in rows],cost)
                    st.write(f"{len(rows)} Fälle · positiv {summary['Positiv %']:.1f} % · Ø netto {summary['Erwartungswert %']:+.2f} % · kleine Stichprobe")
                    for r in rows:
                        r['Netto %']=r['Brutto %']-cost/100
                    st.dataframe(pd.DataFrame(rows).round(2),hide_index=True)
                st.caption('Beide Vergleiche verwenden 5- und 20-Tage-Verlauf, Abstand zur MA20, Schwankung, Position in der Spanne und soweit verfügbar Volumen. Nur vorher abgeschlossene Zeiträume, je Aktie ohne Überschneidung der Folgefenster. Bis zu 10 Chartfälle ohne historische Scores und bis zu 20 protokollierte Fälle aus diesem Verlauf. Letztere verlangen denselben Markt, gleiche Marktphase (auch beidseits unbekannt), ein gemeinsames Signal und höchstens 10 Punkte Scoreabstand. Beide Gruppen können dieselben Fälle enthalten.')
            else:
                st.caption('Noch kein gespeicherter Stand für diese Stufe.')
        if st.toggle('Erwartungswerte und Vergleichsgruppen anzeigen',key=key+'_ei_compare'):
            rows=compare(history,n,cost,full)
            if not rows:
                st.caption('Für diese Stufe fehlen Beobachtungen.')
                return
            df=pd.DataFrame(rows).round(3)
            st.markdown('**Nettoergebnis je Beobachtung**')
            relative = [c for c in df.columns if c.endswith((' PP',' N')) or c=='Referenzen']
            st.dataframe(df.drop(columns=relative),hide_index=True)
            st.caption('Erwartungswert = arithmetisches Mittel nach Kosten, einschließlich Nullergebnissen. N zählt abgeschlossene Fälle. Kleine Gruppen und überlappende Zeiträume liefern unsichere Schätzungen. Ein Fall kann in mehreren Gruppen stehen.')
            st.markdown('**Durchschnittlicher Vorsprung in Prozentpunkten**')
            st.dataframe(df[['Markt','Gruppe']+relative],hide_index=True)
            st.caption('Jeweils Auswahl netto minus Referenz brutto bei gleichem Start und Ende. N zählt passende Paare. Halten = gleiche Startbeträge in allen gültigen Aktien der Ausgangsliste ohne Umschichtung über den gewählten Zeitraum. Grün = grüne Hauptampel derselben Liste. Beide benötigen vollständige Folgekurse ab acht Werten, Grün zusätzlich durchgängig dokumentierte Ampeln. US-Sektor-ETFs und lokale Marktindizes nur bei vorhandenen Kursen. Fehlende Vergleiche bleiben leer.')
