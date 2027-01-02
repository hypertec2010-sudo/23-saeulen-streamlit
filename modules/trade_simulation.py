"""Long-only daily OHLC replay. Never sends orders or requests quotes."""
from collections import defaultdict
from itertools import product
from statistics import mean
import pandas as pd
from . import opportunities as op
from .risk_comparison import from_hits

KEY = 'simulation_ej'
ENTRIES = ('Nächste Eröffnung','Ausbruch bestätigt','Rücktest per Limit')
STOPS = ('Struktur','ATR')
EXITS = ('Ziel','Trailing','Zeit')
WAIT = 5
MAX_BARS = 20 + WAIT


def freeze(ticker, bars, hits, seen, market):
    """Use only the signal prefix. The ATR is frozen at observation."""
    if len(bars)<15:
        return None
    plans = from_hits(bars,hits)['plans']
    if not plans:
        return None
    last = bars[-1]
    atr = mean(max(b['high'],a['close'])-min(b['low'],a['close'])
               for a,b in zip(bars[-15:-1],bars[-14:]))
    return dict(ticker=ticker,market=market,day=last['date'],close=last['close'],
                seen=seen,atr=atr,plans=plans,path=[])


def advance(event, bars, start):
    if len(event['path'])>=MAX_BARS:
        return
    if start is None or abs(bars[start]['close']/event['close']-1)>1e-6:
        event['error']='Kursbasis fehlt oder geändert'
        return
    path = []
    prev = pd.Timestamp(event['day']).date()
    for b in bars[start+1:start+1+MAX_BARS]:
        day = pd.Timestamp(b['date']).date()
        hours = op.bounds(day,event['market'])
        if not hours or op._session_gap(prev,day,event['market']):
            event['error']='Handelstag fehlt oder Kalenderabweichung'
            return
        if hours[0]<=pd.Timestamp(event['seen']):
            event['error']='Erste Folgeeröffnung bereits verstrichen'
            return
        path.append([b['date'],b['open'],b['high'],b['low'],b['close']])
        prev = day
    if path[:len(event['path'])]!=event['path']:
        event['error']='Folgekurse geändert oder verkürzt'
        return
    event.pop('error',None)
    event['path']=path


def capture(book, by_ticker, full_hits):
    """First observed signal group only. Old events can supply real light/live evidence."""
    records=book.setdefault(KEY,{})
    old=defaultdict(list)
    for hit in book.get('events',{}).values():
        required=('seen','day','level','floor','close','dist','kind','target','short','swing')
        if hit.get('ticker') in by_ticker and all(k in hit for k in required):
            old[hit['ticker'],hit['day']].append(hit)
    pending=defaultdict(list)
    for event in records.values():
        if len(event['path'])<MAX_BARS:
            pending[event['ticker']].append(event)
    for ticker,x in by_ticker.items():
        bars=x['bars']
        positions={b['date']:i for i,b in enumerate(bars)}
        for e in pending[ticker]:
            if e['day']<x['day']:
                advance(e,bars,positions.get(e['day']))
        for day,i in list(positions.items())[-90:]:
            for stage in ('base','full'):
                ident='|'.join((stage,ticker,day))
                if ident in records:
                    continue
                if stage=='full':
                    data=full_hits.get(ticker)
                    if not data or data['day']!=day or data['close']!=bars[i]['close']:
                        continue
                    hits,seen=data['hits'],data['seen']
                else:
                    candidates=old.get((ticker,day))
                    if not candidates:
                        continue
                    seen=min(h['seen'] for h in candidates)
                    hits=[h for h in candidates if h['seen']==seen]
                    if any(abs(h['close']/bars[i]['close']-1)>1e-6 for h in hits):
                        continue
                if not hits:
                    continue
                try:
                    stamp=pd.Timestamp(seen)
                    if stamp.tzinfo is None or pd.isna(stamp):
                        continue
                    event=freeze(ticker,bars[:i+1],hits,seen,x['market'])
                except (KeyError,ValueError,TypeError,IndexError,OverflowError):
                    continue
                if event:
                    advance(event,bars,i)
                    records[ident]=dict(event,stage=stage)
    if len(records)>3000:
        days=sorted(e['day'] for e in records.values())
        cutoff=days[-3001]
        book[KEY]={k:e for k,e in records.items() if e['day']>cutoff}


def simulate(event,horizon,entry,stop,exit_mode,days,fee=5,spread=6,slip=2,multiple=1.8):
    """Fees per side; spread is round trip. A resting limit never fills worse."""
    plan=event['plans'][horizon]
    trigger=plan['entry']
    target=plan['target']
    distance=multiple*event['atr']
    floor=plan['stop'] if stop==STOPS[0] else trigger-distance
    rr=(target-trigger)/(trigger-floor) if target and 0<floor<trigger<target else None
    path=event['path']
    result={'Aktie':event['ticker'],'Signal':event['day'],'Setup':', '.join(plan['signals']),
            'Prüfmarke':trigger,'Plan-Stop':floor,'Ziel':target,'Plan-CRV':rr,
            'reif':len(path)>=days+WAIT and not event.get('error')}
    def finish(label):
        return dict(result,Status=label)
    if event.get('error'):
        return finish(event['error'])
    if not 0<floor<trigger or (exit_mode==EXITS[0] and rr is None):
        result['reif']=False
        return finish('Plan nicht prüfbar')
    idx=0
    limit=entry==ENTRIES[2]
    if entry!=ENTRIES[0]:
        for j,bar in enumerate(path[:WAIT]):
            if bar[4]<plan['stop']:
                return finish('Struktur vor Einstieg gebrochen')
            if target and bar[2]>=target:
                return finish('Ziel vor Einstieg erreicht')
            if bar[4]>trigger:
                idx=j+1
                break
        else:
            return finish('Keine Bestätigung' if len(path)>=WAIT else 'Wartet auf Bestätigung')
        if limit:
            while idx<len(path) and idx<=WAIT and path[idx][3]>trigger:
                if target and path[idx][2]>=target:
                    return finish('Ziel vor Rücktest erreicht')
                idx+=1
            if idx>WAIT:
                return finish('Kein Rücktest')
    if idx>=len(path):
        return finish('Wartet auf Einstieg')
    friction=(spread/2+slip)/10000
    fee=fee/10000
    opening=path[idx][1]
    buy=opening*(1+friction)
    if limit:
        buy=min(trigger,buy)
    initial=plan['stop'] if stop==STOPS[0] else buy-distance
    if initial<=0:
        result['reif']=False
        return finish('ATR-Stop nicht verwendbar')
    result.update({'Kaufdatum':path[idx][0],'Kauf':buy,'Startstop':initial,
                   'CRV bei Kauf':(target-buy)/(buy-initial) if target and buy>initial else None})
    active=initial
    for j,(day,o,h,l,c) in enumerate(path[idx:idx+days]):
        intraday=limit and j==0 and o>trigger
        fixed=exit_mode==EXITS[0]
        if not intraday and o<=active:
            why,raw='Stop zur Eröffnung',o
        elif fixed and not intraday and o>=target:
            why,raw='Ziel zur Eröffnung',o
        elif l<=active:
            why,raw=('Stop zuerst · Reihenfolge offen' if fixed and h>=target else 'Stop'),active
        elif fixed and (c>=target if intraday else h>=target):
            why,raw='Ziel',target
        elif j+1==days:
            why,raw='Zeitablauf',c
        else:
            if exit_mode==EXITS[1]:
                active=max(active,c-distance)
            continue
        sell=raw*(1-friction)
        if why.startswith('Ziel'):
            sell=max(target,sell)
        net=sell*(1-fee)-buy*(1+fee)
        result.update({'Verkaufsdatum':day,'Verkauf':sell,'Letzter Stop':active,
                       'Haltedauer':j+1,'Netto %':100*net/(buy*(1+fee)),
                       'Netto R':net/(buy-initial) if buy>initial else None})
        return finish(why)
    return finish('Position offen')


def metrics(rows):
    returns=[r['Netto %'] for r in rows if 'Netto %' in r]
    losses=-sum(v for v in returns if v<0)
    return {'Signale':len(rows),'Trades':len(returns),
            'Positiv %':100*sum(v>0 for v in returns)/len(returns) if returns else None,
            'Ø Trade %':mean(returns) if returns else None,
            'Profitfaktor':sum(v for v in returns if v>0)/losses if losses else None}


def gates(rows):
    matched=[r for r in rows if r['reif'] and r['Plan-CRV'] is not None]
    for label,test in [('Ohne Grenze',lambda v:True),('Ab 1,0R',lambda v:v>=1),
                       ('Ab 1,5R',lambda v:v>=1.5),('Ab 2,0R',lambda v:v>=2),
                       ('Unter 1,5R',lambda v:v<1.5)]:
        chosen=[r for r in matched if test(r['Plan-CRV'])]
        total=sum(r.get('Netto %',0) for r in chosen)
        yield {'Filter':label,**metrics(chosen),'Je Ausgangssignal %':total/len(matched) if matched else None}


def compare(events,horizon,days,**kwargs):
    for entry,stop,exit_mode in product(ENTRIES,STOPS,EXITS):
        rows=[simulate(e,horizon,entry,stop,exit_mode,days,**kwargs) for e in events]
        mature=[r for r in rows if r['reif']]
        base,_,gate,_,below=gates(mature)
        delta=(gate['Je Ausgangssignal %']-base['Je Ausgangssignal %']) if base['Signale'] else None
        yield {'Einstieg':entry,'Stop':stop,'Ausstieg':exit_mode,**metrics(mature),
               'Offen / nicht prüfbar':len(rows)-len(mature),
               'CRV-Fälle':base['Signale'],'Trades unter 1,5R':below['Trades'],
               'Trades ab 1,5R':gate['Trades'],'Effekt 1,5R (PP)':delta}
