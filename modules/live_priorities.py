"""Presentation and observation of the Live-Screener's existing closed-bar evidence."""
from statistics import median
import pandas as pd
from . import radar_weighting as weights
from . import opportunities as op

KEY = 'live_weight_du'
FILTERS = ['Alle', 'Mit Hinweis', 'Ab Normal', 'Ab Erhöht', 'Ab Hoch', 'Nur Sehr hoch',
           'Mindestens zwei Gruppen', 'Nur ohne Hinweis', 'Nicht prüfbar',
           'Score ab 60', 'Score ab 75', 'Score ab 85']
ORDER = ['Bisherige Reihenfolge', 'Kurzfrist zuerst', 'Swing zuerst',
         'Kurzfrist-Score', 'Swing-Score', 'Δ Kurzfrist', 'Δ Swing']
HELP = ('Die Zahl zählt unterschiedliche Signalgruppen. 🟣 ab vier · 🟢 drei oder zwei mit Grün · '
        '🟡 übrige Hinweise · ⚪ 0 kein Hinweis · – nicht prüfbar. '
        'Die Hauptampel bleibt unabhängig. Beide Filter gelten gleichzeitig.')


def assess(ticker, score, hits):
    row = dict(ticker=ticker, light_score=score if score is not None else -1, signals=hits)
    row['weights'] = {field:weights.assess(row,field) for field in weights.FIELDS.values()}
    return row


def passes(w, option):
    if option=='Alle':return True
    if option=='Nicht prüfbar':return w is None
    if w is None:return False
    if option=='Mindestens zwei Gruppen':return w['count']>=2
    if option=='Nur ohne Hinweis':return w['count']==0
    return w['tier']>=FILTERS.index(option)


def view(frame, ratings, order=ORDER[0], short='Alle', swing='Alle'):
    """Only modify the display copy. Never sort by rendered emoji or editor position."""
    out=frame.copy().reset_index(drop=True)
    if 'Ticker' not in out:
        return out
    records=[ratings.get(str(t).strip().upper()) for t in out.Ticker]
    keep=[]
    for i,r in enumerate(records):
        values=r['weights'] if r else {}
        def eligible(name,field,choice):
            if choice.startswith('Score ab '):
                score=(r or {}).get('trading',{}).get(name)
                return score is not None and score>=int(choice.split()[-1])
            return passes(values.get(field),choice)
        if eligible('Kurzfrist','short',short) and eligible('Swing','swing',swing):
            keep.append(i)
    for name,field in weights.FIELDS.items():
        out[name]=[weights.label(r['weights'][field]) if r else '–' for r in records]
    from . import trading_scores as ts
    scores=[r.get('trading',{}) if r else {} for r in records]
    for name in ts.W:
        out[name+'-Score']=[ts.label(s,name) for s in scores]
    from .phase_one import label as phase_label
    out['Marktsignale']=[phase_label((r or {}).get('phase',{})) for r in records]
    if order in ORDER[3:]:
        def rank(i):
            change=order.startswith('Δ')
            name=order.split()[-1] if change else order.split('-')[0]
            val=(scores[i].get('delta',{}) if change else scores[i]).get(name)
            return val is None,-(val or 0)
        keep.sort(key=rank)
    elif order!=ORDER[0]:
        field=weights.FIELDS[order.split()[0]]
        keep.sort(key=lambda i:(0,weights.key(records[i],field)) if records[i] else (1,()))
    return out.iloc[keep].reset_index(drop=True)


def controls(st,frame,ratings,only_active=False):
    a,b,c=st.columns(3)
    order=a.selectbox('Priorität oder Score sortieren',ORDER,key='du_order')
    short=b.selectbox('Kurzfrist filtern',FILTERS,key='du_short')
    swing=c.selectbox('Swing filtern',FILTERS,key='du_swing')
    st.caption(HELP)
    st.caption('Trading-Score 0–100 mit Veränderung in Punkten zum letzten früheren Scan-Tag. * Teilbewertung · Δ – ohne Vergleich. Über die Sortierung auch nach stärkstem Anstieg sortierbar.')
    if only_active:
        st.caption('„Nur grün/gelb“ ist aktiv. Zum Anzeigen roter und weißer Aktien diesen Filter deaktivieren.')
    shown=view(frame,ratings,order,short,swing)
    if shown.empty and not frame.empty:
        st.info('Keine Aktie erfüllt beide Prioritätsfilter. Einen Filter auf „Alle“ stellen.')
    return shown


def pending(history):
    by_ticker={}
    for e in history.values():
        if '20' not in e['results']:
            by_ticker.setdefault(e['ticker'],[]).append(e)
    return by_ticker


def observe(history, prior, row, bars, score, hits, now):
    ticker=row['Ticker']
    day=bars[-1]['date']
    for e in prior.get(ticker,[]):
        if e['day']<day:
            op.follow(e,bars,op.market_for(ticker),price_only=True)
    ident=ticker+'|'+day
    if ident in history:return
    rated=assess(ticker, score, hits)['weights']
    e=dict(ticker=ticker,day=day,seen=now.isoformat(),close=bars[-1]['close'],
           lamp=str(row.get('Ampel','–')),results={})
    for field,w in rated.items():
        e[field]=[w['tier'],w['count']]
    history[ident]=e


def trim(history):
    if len(history)>12000:
        days=sorted({e['day'] for e in history.values()})
        for day in days:
            for k in [k for k,e in history.items() if e['day']==day]:
                del history[k]
            if len(history)<=12000:break


def report(history,field,n,cost):
    buckets,detail={},[]
    for e in history.values():
        tier,count=e[field]
        change=e['results'].get(str(n))
        net=None if change is None else change-cost/100
        buckets.setdefault((tier,count),[]).append(net)
        detail.append({'Tag':e['day'],'Ticker':e['ticker'],'Priorität':weights.LABELS[tier],
                       'Gruppen':count,'Hauptampel':e['lamp'],'Netto %':net,
                       'Stand':'Ausgewertet' if net is not None else e.get('error','Noch keine Folgedaten')})
    grouped=[]
    for tier,count in sorted(buckets,reverse=True):
        values=buckets[tier,count]
        ready=[v for v in values if v is not None]
        grouped.append({'Priorität':weights.LABELS[tier],'Gruppen':count,'Erfasst':len(values),
                        'Auswertbar':len(ready),'Median netto %':median(ready) if ready else None,
                        'Positiv %':100*sum(v>0 for v in ready)/len(ready) if ready else None})
    return grouped,detail


def outcomes(st,history,n,cost,*,single=False):
    title='Sofort' if single else 'Live'
    prefix='dy' if single else 'du'
    if not st.checkbox(f'Erfolgskontrolle nach {title}-Priorität anzeigen',key=prefix+'_results'):return
    horizon=st.radio(f'{title}-Priorität auswerten',list(weights.FIELDS),horizontal=True,key=prefix+'_profile')
    groups,detail=report(history,weights.FIELDS[horizon],n,cost)
    st.caption(f'{n} Handelstage ab Tagesschluss · {cost} Basispunkte Modellkosten. Der erste prüfbare Stand je Aktie und Handelstag zählt, einschließlich null Gruppen. Filter der Haupttabelle ändern den Verlauf nicht. Fehlende Folgekurse bleiben offen. Keine ausgeführten Trades.')
    st.dataframe(pd.DataFrame(groups).round(2),hide_index=True)
    if st.checkbox(f'{title}-Prioritäten je Aktie und Tag',key=prefix+'_details'):
        table=pd.DataFrame(detail).sort_values(['Tag','Ticker'],ascending=[False,True])
        st.dataframe(table.round(3),hide_index=True)
        st.download_button(f'{title}-Prioritäten als CSV',table.to_csv(index=False).encode('utf-8-sig'),
                           file_name=f'{title}_{horizon}_{n}T.csv',key=prefix+'_csv')
