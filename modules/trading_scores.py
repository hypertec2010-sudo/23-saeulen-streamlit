"""Experimental, long-only daily model. Inputs have passed opportunities.validated."""
from statistics import mean, median
from math import sqrt
import pandas as pd
from . import opportunities as op, radar_weighting as weights

KEY = 'trading_ea'
FULL = 'trading_full_ea'
NAMES = ('Momentum und Beschleunigung','Frühe Drehung','Experimentelle Signalgruppen',
         'Chartformationen','Volumen und Akkumulation','Unterstützung und Fokus',
         'Trendstruktur','Relative Stärke','Timing und CRV')
W = {'Kurzfrist':(20,15,15,10,10,10,5,5,10),'Swing':(10,10,15,15,10,10,15,5,10)}
BANDS = [(85,'🟣'),(75,'🟢'),(60,'🟡'),(45,'⚪'),(30,'🟠'),(0,'🔴')]


def clip(x):
    return min(100,max(0,round(x)))


def band(x):
    if x is None:return '–'
    return next(f'{color} {low}–{100 if i==0 else BANDS[i-1][0]-1}'
                for i,(low,color) in enumerate(BANDS) if x>=low)


def formation(patterns,dates,price,atr,short):
    bull=bear=0
    for p in patterns:
        if p.get('projection_touched') or p.get('break_before_known'):continue
        side=p.get('direction')
        if side not in (1,-1):continue
        if p.get('phase')=='confirmed' and p.get('confirmed_at') in dates:
            age=len(dates)-1-dates.index(p['confirmed_at'])
            strength=max(0,50-age*(16 if short else 7))
        elif p.get('phase')=='forming' and op.num(p.get('boundary_now')):
            gap=side*(p['boundary_now']-price)
            strength=round(30*(1-gap/(atr*(1 if short else 2)))) if gap>=0 else 0
        else:continue
        if side==1:bull=max(bull,strength)
        else:bear=max(bear,strength)
    return 50+bull-bear


def calculate(row,bars,hits,history=None):
    """Deduplicate signal families. Do not award extra points for the combination rule."""
    if len(bars)<60:return {}
    c,h,l=([float(b[k]) for b in bars] for k in ('close','high','low'))
    dates=[b['date'] for b in bars]
    p=c[-1]
    atr=mean(max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1])) for i in range(-14,0))
    if atr<=0:return {}
    extra=row[op.KEY]
    v=[op.num(extra['volumes'].get(d)) for d in dates[-20:]]
    vol=None
    if all(x and x>0 for x in v):
        flow=sum(x*(2*c[i]-h[i]-l[i])/(h[i]-l[i]) for i,x in enumerate(v,-20) if h[i]>l[i])
        vol=clip(50+110*flow/sum(v))
    bench=extra['bench']
    ref=[op.num(bench.get(d)) for d in dates[-16:]]
    rs=None
    if extra.get('index') and all(x and x>0 for x in ref) and sorted(d for d in bench if dates[-16]<=d<=dates[-1])==dates[-16:]:
        rs=clip(50+500*(p/c[-16]-ref[-1]/ref[0]))
    ma10,ma20,ma50=[mean(c[-n:]) for n in (10,20,50)]
    trend=20*sum([p>ma10,p>ma20,p>ma50,ma20>ma50,ma50>mean(c[-55:-5])])
    rsi=op.ds.wilder_rsi(c)
    turn=clip(45+2*(rsi[-1]-rsi[-4])+15*(l[-1]>l[-2])-20*(p<min(l[-11:-1]))
              +15*(min(rsi[-6:-1])<35 and rsi[-1]>40))
    # Three independent level sources. Nearby averages vote only once.
    lows=[l[i] for i in range(len(l)-58,len(l)-2) if l[i]==min(l[i-2:i+3])]
    low,high=min(l[-50:]),max(h[-50:])
    sources=[lows,[ma10,ma20,ma50],[high-r*(high-low) for r in (.382,.5,.618)]]
    near=[q for group in sources for q in group if 0<=p-q<=1.5*atr]
    focus=max((sum(any(abs(q-x)<=.3*atr and x<=p for x in group) for group in sources) for q in near),default=0)
    support=clip(35+20*focus-25*(p<min(l[-21:-1])))
    zones=row.get('__focus_zones')
    complete=isinstance(zones,dict) and zones.get('available') and not zones.get('stale') and zones.get('basis_date')==dates[-1]
    if complete:
        valid=[z for z in zones.get('zones',[]) if isinstance(z,dict) and op.num(z.get('low')) and op.num(z.get('high'))]
        below=max([min(3,int(z.get('count',0))) for z in valid if 0<p-z['high']<=1.5*atr]+[0])
        overhead=any(0<z['low']-p<=.6*atr for z in valid)
        # A nearby zone may reinforce a pivot, but is never a separate vote.
        support=clip(35+20*max(int(bool(near)),below)-25*(p<min(l[-21:-1]))-15*overhead)
    result=dict(focus='Fokus-Zonen' if complete else 'Näherung',day=dates[-1],ticker=row['Ticker'],parts={},coverage={},delta={},previous={})
    for name,field in weights.FIELDS.items():
        short=name=='Kurzfrist'
        n=3 if short else 10
        momentum=clip(50+(20*(p-c[-1-n])+8*(p-2*c[-1-n]+c[-1-2*n]))/(atr*sqrt(n)))
        pattern=formation(row['__chart_patterns'].get('patterns',[]),dates,p,atr,short)
        w=weights.assess({'signals':hits},field)
        reps=weights.representatives({'signals':hits},field)
        level,floor,target=weights.levels(reps)
        result.setdefault('evidence',{})[name]=dict(level=level,floor=floor,target=target,
            signals=[dict(kind=x['kind'],why=x.get('why','')) for x in reps])
        signals=clip(20+19*w['count']+9*w['green'])
        if w['count']:
            limit=min(2 if short else 5,100*atr/p*(1 if short else 2))
            timing=clip(50*(1-w['distance']/limit)+(min(50,25*w['rr']) if w['rr'] is not None else 0))
        else:
            timing=25
        parts=[momentum,turn,signals,pattern,vol,support,trend,rs,timing]
        extension=max(0,(p-(ma10 if short else ma20))/atr-(1.5 if short else 2))
        penalty=min(20,round(10*extension))
        total=sum(a*b for a,b in zip(W[name],parts) if b is not None)
        coverage=sum(a for a,b in zip(W[name],parts) if b is not None)
        result[name]=clip(total/coverage-penalty) if coverage>=85 else None
        result['coverage'][name]=coverage
        result['parts'][name]=parts
        result.setdefault('penalty',{})[name]=penalty
        result.setdefault('rr',{})[name]=w['rr']
    for d in reversed(dates[:-1]):
        prev=(history or {}).get(row['Ticker']+'|'+d)
        if not prev:continue
        result['previous']=dict(day=d)
        for name in W:
            if prev.get(name) is not None and result[name] is not None:
                result['delta'][name]=result[name]-prev[name]
        break
    return result


def observe(history, pending, row, bars, score, now):
    t=row['Ticker']
    positions={b['date']:i for i,b in enumerate(bars)}
    for e in pending.get(t,[]):
        if e['day']>=bars[-1]['date']:continue
        op.follow(e,bars,op.market_for(t),price_only=True)
        start=positions.get(e['day'])
        if start is not None and not e.get('error'):
            for n in op.DAYS:
                if str(n) in e['results'] and start+n<len(bars):
                    e['low'][str(n)]=100*(min(b['low'] for b in bars[start+1:start+n+1])/e['close']-1)
    if not score:return
    day=score['day']
    history.setdefault(t+'|'+day,dict(ticker=t,day=day,seen=now.isoformat(),close=bars[-1]['close'],
                        results={},low={},model_rr=score['rr'],coverage=score['coverage'],**{name:score[name] for name in W}))


def report(history,n,cost):
    rows=[]
    for name in W:
        groups={}
        for e in history.values():
            if e.get(name) is None:continue
            groups.setdefault(band(e[name]),[]).append(e)
        for group,events in sorted(groups.items(),key=lambda x:-x[1][0][name]):
            net=[e['results'][str(n)]-cost/100 for e in events if str(n) in e['results']]
            lows=[min(0,e['low'][str(n)]) for e in events if str(n) in e['low']]
            rows.append({'Horizont':name,'Scoreklasse':group,'Erfasst':len(events),'Auswertbar':len(net),
                'Median netto %':median(net) if net else None,'Positiv %':100*sum(x>0 for x in net)/len(net) if net else None,
                'Median Rückgang %':median(lows) if lows else None,'Größter Rückgang %':min(lows) if lows else None})
    return rows


def label(s,name):
    if not s or s.get(name) is None:return '–'
    delta=s['delta'].get(name)
    return f"{band(s[name])[0]} {s[name]}  "+('Δ –' if delta is None else f'{delta:+d}')+(' *' if s['coverage'][name]<100 else '')


def explain(st,s):
    if not s:
        st.caption('Trading-Scores derzeit nicht prüfbar.')
        return
    st.write(' · '.join(name+' '+label(s,name) for name in W))
    st.caption('Tagesschluss '+s['day']+' · Δ zum letzten erfassten früheren Handelstag '+s['previous'].get('day','–')+
               ' · * Teilbewertung. Die Scores ändern keine Einstiegssperren.')
    with st.expander('Was beeinflusst die Trading-Scores?'):
        st.caption('Fokus-Zonen der Analyse und nahe Unterstützung berücksichtigt.' if s.get('focus')=='Fokus-Zonen'
                   else 'Vereinfachte Fokus-Berechnung aus Tiefpunkten, Durchschnitten und Fibonacci-Marken.')
        for name in W:
            values=[((x-50)*W[name][i],NAMES[i]) for i,x in enumerate(s['parts'][name]) if x is not None]
            good=[k for v,k in sorted(values,reverse=True) if v>0][:2]
            bad=[k for v,k in sorted(values) if v<0][:2]
            st.write(name+' · Stärken '+(', '.join(good) or '–')+' · Schwächen '+(', '.join(bad) or '–'))
        rows=[]
        for i,k in enumerate(NAMES):
            rows.append({'Bereich':k,**{name:('fehlt' if s['parts'][name][i] is None else str(s['parts'][name][i]))+f' / Gewicht {W[name][i]} %' for name in W}})
        st.table(pd.DataFrame(rows).set_index('Bereich'))
        for name in W:
            st.write(f"{name} · Abdeckung {s['coverage'][name]} % · Abzug für Überdehnung {s['penalty'][name]} Punkte"+
                     (' · Kein belegtes CRV, keine CRV-Punkte' if s['rr'][name] is None else f" · CRV {s['rr'][name]:.2f}"))
        st.caption('Fehlende Volumen- oder Indexdaten bleiben offen. Verfügbare Gewichte werden auf 100 % umgerechnet. 50 Punkte je Bereich sind die Mitte der Skala. Kurzfrist 1–7 Handelstage, Swing 1–4 Wochen. Experimentell, keine Gewinnwahrscheinlichkeit.')


def outcomes(st,history,key):
    with st.expander('Erfolgskontrolle nach Trading-Score · Kurzfrist und Swing'):
        if not history:
            st.caption('Noch keine gespeicherten Score-Beobachtungen.')
            return
        n=st.selectbox('Handelstage ab Erfassung',op.DAYS,index=2,key=key+'_days')
        cost=st.number_input('Modellkosten in Basispunkten',min_value=0,value=10,key=key+'_bps')
        table=pd.DataFrame(report(history,n,cost)).round(2)
        if not table.empty:
            st.table(table.set_index(['Horizont','Scoreklasse']).fillna('–'))
        st.caption('Erster Score je Aktie und Handelstag. Schlusskurs bis Folgeschluss abzüglich Modellkosten. Rückgang vom Ausgangsschluss bis zum tiefsten Folgetief. Offene Fälle fehlen in den Kennzahlen. Beobachtungen können sich überschneiden. Keine simulierten Käufe.')
