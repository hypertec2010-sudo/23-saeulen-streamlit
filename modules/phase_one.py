"""Experimental, daily cross-section. Only supplied bars, cached indices and known sectors."""
from collections import defaultdict
from statistics import mean, median
from math import prod
import pandas as pd

from . import opportunities as op
from .pie_groups import sector


MIN_LIST=8
SCOPE=('phase_one_context_eh',)
KEY='phase_eh'
# The existing benchmark selector sometimes defaults to SPY outside the US.
# Only allow local mappings; never interpret that fallback as the local market.
INDEX={'US':'SPY','XETRA':'^GDAXI','XPAR':'^FCHI','XAMS':'^AEX','XBRU':'^BFX',
       'XMIL':'FTSEMIB.MI','XMAD':'^IBEX','XSWX':'^SSMI','XLON':'^FTSE',
       'XSTO':'^OMX','XCSE':'^OMXC25','XOSL':'^OSEAX','XHEL':'^OMXH25',
       'XWBO':'^ATX','XLIS':'PSI20.LS','XTSE':'^GSPTSE','XTKS':'^N225',
       'XASX':'^AXJO','XHKG':'^HSI','XSES':'^STI','XBOM':'^BSESN','XSHG':'000001.SS',
       'XKRX':'^KS11','XTAI':'^TWII','BVMF':'^BVSP','XMEX':'^MXX','XNZE':'^NZ50'}


def reference(storage):
    try:
        return op.read(storage,SCOPE)[1].get('latest',{})
    except Exception:
        return {}


def share(storage,items,source):
    if not items or not storage:return
    key,book=op.read(storage,SCOPE,True)
    latest=book.setdefault('latest',{})
    for t,x in items.items():
        prev=latest.get(t,{})
        if prev.get('day','')>x['day']:continue
        if prev.get('day')==x['day'] and prev.get('phase') and not x.get('phase'):
            if x.get('sector') and not prev.get('sector'):prev['sector']=x['sector']
            continue
        latest[t]=dict(x,source=source)
    if len(latest)>2500:
        book['latest']=dict(sorted(latest.items(),key=lambda z:z[1]['day'])[-2500:])
    if not storage.save_namespace(key,book):raise ValueError('Marktvergleich nicht gespeichert')


def read_row(row,now):
    bars,extra=op.validated(row,now)
    t=row['Ticker']
    m=op.market_for(t)
    days=[b['date'] for b in bars]
    if any(op._session_gap(pd.Timestamp(a).date(),pd.Timestamp(b).date(),m)
           for a,b in zip(days[-51:-1],days[-50:])):
        raise ValueError('Lücke in den letzten 51 Handelstagen')
    c=[b['close'] for b in bars]
    r=[100*(b/a-1) for a,b in zip(c[-21:-1],c[-20:])]
    name=extra.get('index')
    bench=extra.get('bench',{}) if name and INDEX.get(m)==name else {}
    ref=[op.num(bench.get(d)) for d in days[-21:]]
    br=[100*(b/a-1) for a,b in zip(ref,ref[1:])] if all(x and x>0 for x in ref) else []
    return dict(ticker=t,day=days[-1],market=m,bars=bars,close=c[-1],c=c,r=r,
                dates=days[-21:],idx=name if bench else '',bench=bench,br=br,
                sector=sector(row) or sector(extra),vol=extra['volumes'])


def compression(row):
    bars=row['bars']
    c=row['c']
    v=[op.num(row['vol'].get(b['date'])) for b in bars[-20:]]
    widths=[]
    for i in range(max(5,len(bars)-59),len(bars)+1):
        block=bars[i-5:i]
        widths.append((max(b['high'] for b in block)-min(b['low'] for b in block))/c[i-1])
    percentile=100*sum(x<=widths[-1] for x in widths)/len(widths)
    ceiling=max(b['high'] for b in bars[-21:-1])
    floor=min(b['low'] for b in bars[-21:-1])
    gap=100*(ceiling/c[-1]-1)
    downside=100*(1-floor/c[-1])
    rising=min(b['low'] for b in bars[-5:])>min(b['low'] for b in bars[-10:-5])
    falling=max(b['high'] for b in bars[-5:])<max(b['high'] for b in bars[-10:-5])
    quiet=mean(v[-5:])<.85*mean(v[:-5]) if all(x and x>0 for x in v) else None
    potential=percentile<=20
    bias='offen'
    if potential and 0<=gap<=2 and rising and c[-1]>mean(c[-10:]):bias='aufwärts'
    elif potential and 0<=downside<=2 and falling and c[-1]<mean(c[-10:]):bias='abwärts'
    return dict(tight=potential,width=round(percentile,1),bias=bias,quiet=quiet,
                ceiling=ceiling,floor=floor,gap=round(gap,2),downside=round(downside,2))


def breadth(group):
    def share(n,lag):
        return 100*mean([x['c'][-1-lag]>mean(x['c'][-n-lag:len(x['c'])-lag]) for x in group])
    a,b,old=share(20,0),share(50,0),share(20,1)
    lows=100*mean([x['c'][-1]<min(x['c'][-21:-1]) for x in group])
    if a<20 and lows>=25:phase='Panikphase'
    elif a>=85 and b>=75:phase='Überhitzung'
    elif a>=60 and b>=50:phase='Aufwärtstrend'
    elif a>=35 and (a-old>=10 or b<40 and a>b+10):phase='Frühe Erholung'
    elif a<40 and (lows>=15 or a<old):phase='Abverkauf'
    elif a<40:phase='Bodenbildung'
    else:phase='Uneinheitlich'
    return dict(phase=phase,ma20=round(a,1),ma50=round(b,1),change=round(a-old,1),lows=round(lows,1),size=len(group))


def ret(c,start,end):
    return 100*(c[end]/c[start]-1)


def rotations(group):
    sectors=defaultdict(list)
    for x in group:
        if x['sector']:sectors[x['sector']].append(x)
    eligible={s:g for s,g in sectors.items() if len(g)>=3}
    if len(eligible)<2:return {}
    def moves(g):
        return [median(ret(x['c'],a,b) for x in g) for a,b in [(-11,-6),(-6,-1)]]
    old,new=moves(group)
    result={}
    for s,g in eligible.items():
        a,b=moves(g)
        excess=b-new
        delta=excess-(a-old)
        result[s]=dict(sector_n=len(g),sector_excess=round(excess,2),rotation=round(delta,2),
                       flow='Zulegen' if delta>=1 and excess>0 else 'Nachlassen' if delta<=-1 and excess<0 else 'Neutral')
    return result


def signals(x,ref,reference_name):
    if not ref:return {}
    diffs=[a-b for a,b in zip(x['r'],ref) if b<0]
    out=dict(reference=reference_name,red=len(diffs))
    if len(diffs)<3:return out
    edge=mean(diffs)
    defensive=edge>=.5 and sum(z>0 for z in diffs)/len(diffs)>=.6
    c=x['c']
    better=ret(c,-6,-1)>100*(prod(1+y/100 for y in ref[-5:])-1)
    higher=min(c[-5:])>min(c[-10:-5])
    return dict(out,edge=round(edge,2),defensive=defensive,
                leader=defensive and better and higher and c[-1]>mean(c[-10:]),
                higher=higher,better=better)


def evaluate(rows,now,known=None,source='',single=False):
    known=known or {}
    groups=defaultdict(dict)
    for row in rows:
        try:
            x=read_row(row,now)
            prev=known.get(x['ticker'],{})
            if not x['sector'] and prev.get('day','')<=x['day']:
                x['sector']=prev.get('sector','')
            groups[x['market'],tuple(x['dates'])][x['ticker']]=x
        except (ValueError,TypeError,KeyError,IndexError,OverflowError):
            continue
    output={}
    for (m,dates),items in groups.items():
        group=list(items.values())
        broad=len(group)>=MIN_LIST
        base=breadth(group) if broad else {}
        sectors=rotations(group) if broad else {}
        avg=[mean(rs) for rs in zip(*(x['r'] for x in group))] if broad else []
        indices={x['idx']:x['br'] for x in group if x['br']}
        ref=indices.get(INDEX.get(m),[])
        for t,x in items.items():
            f=dict(ticker=t,day=x['day'],market=m,close=x['close'],sector=x['sector'],source=source,
                   **base,**compression(x),**sectors.get(x['sector'],{}))
            prev=known.get(t,{})
            if single and prev.get('day')==x['day'] and prev.get('market')==m and prev.get('close')==x['close']:
                for k in ('phase','ma20','ma50','change','lows','size','source','reference','red','edge','defensive','leader','higher','better'):
                    if k in prev:f[k]=prev[k]
                if prev.get('sector')==x['sector']:
                    for k in ('rotation','sector_excess','sector_n','flow'):
                        if k in prev:f[k]=prev[k]
            if ref or avg:
                for k in ('reference','red','edge','defensive','leader','higher','better'):
                    f.pop(k,None)
                f.update(signals(x,ref or avg,INDEX[m] if ref else 'Liste'))
            output[t]=f
    return output


def label(x):
    labels=[]
    if x.get('leader'):labels.append('⭐ Erholungsführer')
    elif x.get('defensive'):labels.append('🛡 Stärke')
    if x.get('tight'):labels.append('⚡ '+x['bias'])
    if x.get('flow')=='Zulegen':labels.append('↗ Sektor')
    return ' · '.join(labels) or ('–' if x else 'offen')
