"""Experimental Pie development states from closed evidence, independent of lamp.

Own explicit short-window heuristics, not an implementation of an academic
momentum portfolio and not calibrated profit probabilities. Peers use a common
native-currency price window; ranking alone never creates a purchase signal.
"""
import math
from statistics import median
import pandas as pd
from modules.trade_watch import number
from modules.chart_markets import market_for,completed_day
from modules.pattern_relevance import assess

SIGNAL_POLICY='pie_signal_v30.21dj'
LABELS={'unknown':'Daten fehlen','deteriorating':'Schwach · weiter nachlassend',
        'broken':'Frischer Strukturbruch','weak':'Schwach · kein neuer Abwärtsimpuls',
        'stabilizing':'Schwach · zunehmend stabil','recovery':'Frühe Erholung bestätigt',
        'strong':'Stabiler Aufwärtstrend','extended':'Erholung weit gelaufen',
        'neutral':'Ohne klare Entwicklung'}


def _early(row,p,price):
    from modules.early_reversal import POLICY
    early=row.get('__early_reversal')
    if (not isinstance(early,dict) or early.get('policy')!=POLICY or not early.get('available')
            or early.get('basis_date')!=p['basis_date'] or early.get('market')!=market_for(p['ticker'])
            or early.get('ticker') not in (None,p['ticker'])):return {}
    metrics=early.get('metrics') or {};reference=number(metrics.get('price'))
    if reference is None or abs(reference-price)>max(1e-8,price*1e-6):return {}
    families={v for v in early.get('families',[]) if v in {'Kurs','Momentum','Volumen','Umkehrmuster'}}
    evidence={v.get('family') for v in early.get('evidence',[]) if isinstance(v,dict) and v.get('date')==p['basis_date']}
    families &= evidence
    if 'Kurs' not in families or len(families)<2:return {}
    invalidation=number(early.get('invalidation'))
    if invalidation is None or invalidation<=0 or price<invalidation:return {}
    if early.get('state')=='early':
        line=number(early.get('confirmation'))
        if (len(families)<3 or not metrics.get('price_break') or not metrics.get('recent_decline')
                or line is None or line<=0 or price<=line):return {}
    return dict(state=early.get('state'),families=sorted(families))


def classify(row,*,now=None):
    from modules.chart_patterns import POLICY
    row=row or {};ticker=str(row.get('Ticker') or '').strip().upper()
    out=dict(ticker=ticker,basis_date='',state='unknown',regime='unknown',
        reason='Vollständiger frischer Chartbeleg fehlt.',fresh=False,signal_policy=SIGNAL_POLICY,
        ret5=None,ret20=None,rank=None,peer_count=0,peer_window='',peer_note='Vergleich noch nicht geprüft.')
    p=row.get('__chart_patterns')
    if not isinstance(p,dict) or p.get('policy')!=POLICY or not p.get('available') or p.get('ticker')!=ticker or p.get('stale'):return out
    date=str(p.get('basis_date') or '')
    try:
        expected=completed_day(pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC'),market_for(ticker)).isoformat()
        if date!=expected:return dict(out,basis_date=date,reason='Tagesstand nicht aktuell.')
    except (ValueError,TypeError):return out
    bars=p.get('chart') or []
    if len(bars)<60 or str(bars[-1].get('date'))!=date:return out
    dates=[str(b.get('date') or '') for b in bars]
    if dates!=sorted(set(dates)):return out
    try:pd.to_datetime(dates,format='%Y-%m-%d',errors='raise')
    except (ValueError,TypeError):return out
    closes=[number(c.get('close')) for c in bars]
    if any(v is None or v<=0 for v in closes):return out
    close=closes[-1];ma50=sum(closes[-50:])/50;old50=sum(closes[-55:-5])/50
    ema=pd.Series(closes).ewm(span=10,adjust=False).mean()
    ret5=(close/closes[-6]-1)*100;ret20=(close/closes[-21]-1)*100
    if not all(math.isfinite(v) for v in [ma50,old50,ret5,ret20,float(ema.iloc[-1]),float(ema.iloc[-4])]):return out
    atr=number(p.get('atr')) or close*.01
    if atr<=0:atr=close*.01
    price_break=close<min(closes[-21:-1])-.1*atr and close<closes[-2]
    bearish=any(isinstance(v,dict) and v.get('direction')==-1 and v.get('phase')=='confirmed' and assess(p,v,'Swing')['eligible'] for v in p.get('patterns',[]))
    early=_early(row,p,close)
    extended=(close-float(ema.iloc[-1])>2*atr or (close-closes[-4]>3*atr and (close/closes[-4]-1)*100>=6)
              or early.get('state')=='extended')
    weak=close<ma50 and ma50<old50 and ret20<=-5
    short_worse=ret5<=-2 and close<float(ema.iloc[-1]) and ema.iloc[-1]<ema.iloc[-4]
    stable=ret5>=0 and ema.iloc[-1]>=ema.iloc[-4] and close>=float(ema.iloc[-1])
    out.update(basis_date=date,fresh=True,price=close,ma50=ma50,ret5=ret5,ret20=ret20,
               _closes=dict(zip(dates,closes)),hint_families=early.get('families',[]))
    if price_break or bearish:
        regime='broken';state='reduce'
        reason='Neues 20-Tage-Schlusstief.' if price_break else 'Frisches bestätigtes bärisches Muster.'
    elif extended:
        regime='extended';state='hold';reason='Erholung bereits weit gelaufen; bestehendes Gewicht beobachten, keine signalbedingte Aufstockung.'
    elif early.get('state')=='early':
        regime='recovery';state='increase';reason='Frühe Erholung: frische Kursbestätigung und mindestens drei unabhängige Hinweisarten. Begrenzte Wiederaufstockung separat prüfen.'
    elif early.get('state')=='watch' or (weak and stable):
        regime='stabilizing';state='hold';reason='Schwacher mittelfristiger Trend, aber Stabilisierung im kurzen Verlauf. Alte Verluste allein lösen keine signalbedingte Reduktion aus.'
    elif weak and short_worse:
        regime='deteriorating';state='reduce';reason='Unter fallender MA50 und mindestens 5 Prozent Verlust über 20 Tageskerzen; zusätzlich mindestens 2 Prozent Verlust über fünf Kerzen bei weiter fallender EMA10.'
    elif weak:
        regime='weak';state='hold';reason='Mittelfristig schwach, aber kein bestätigter neuer Abwärtsimpuls. Bestand beobachten.'
    elif close>ma50 and ma50>old50 and ret5>0 and ret20>0 and close>float(ema.iloc[-1]):
        regime='strong';state='increase';reason='Kurs über steigender MA50 und EMA10; positive Entwicklung über fünf und 20 Tageskerzen. Hauptampel nicht als Pie-Gewichtung verwendet.'
    else:
        regime='neutral';state='hold';reason='Keine ausreichend klare neue Entwicklung; bestehendes Gewicht beibehalten.'
    from modules.risk_calculator import risk_basis_from_row
    from modules.data_freshness import bar_date
    risk=risk_basis_from_row(row) or {};risk_date=bar_date(risk.get('data_date'))
    out.update(regime=regime,state=state,reason=reason,crv=number(risk.get('crv')),
               crv_eligible=bool(risk.get('crv_eligible') and risk_date is not None and risk_date.isoformat()==date))
    if state=='increase' and row.get('__diag_setup_earnings_block',row.get('__setup_earnings_block',False)):
        out.update(state='hold',reason=reason+' Keine Aufstockungsprüfung bei bekannter Earnings-Sperre.')
    return out


def peers(signals):
    """Complete selected cohort, same dates, native PRICE returns (not TR/FX)."""
    result={k:dict(v) for k,v in signals.items()}
    n=len(result)
    def unavailable(reason):
        for s in result.values():s['peer_note']=reason
        return result
    if n<3:return unavailable('Mindestens drei Pie-Titel für den relativen Vergleich nötig; keine Ranggewichtung.')
    if any(not s.get('fresh') or not s.get('_closes') for s in result.values()):
        return unavailable('Pie-Vergleich unvollständig; fehlende oder alte Titel werden nicht aus dem Korb gerechnet.')
    dates=sorted(set.intersection(*(set(s['_closes']) for s in result.values())))
    if len(dates)<21:return unavailable('Weniger als 21 gemeinsame Tagesdaten; keine Ranggewichtung.')
    if any((pd.Timestamp(s['basis_date'])-pd.Timestamp(dates[-1])).days>4 for s in result.values()):
        return unavailable('Gemeinsamer Vergleichsstand zu weit vom aktuellen Tagesstand entfernt.')
    scores={}
    for t,s in result.items():
        c=s['_closes'];r5=(c[dates[-1]]/c[dates[-6]]-1)*100;r20=(c[dates[-1]]/c[dates[-21]]-1)*100
        scores[t]=round((r5+r20)/2,10)
    center=median(scores.values())
    values=pd.Series(scores);ranks=values.rank(method='average',pct=False)
    for t,s in result.items():
        rank=(float(ranks[t])-1)/(n-1)*100
        s.update(rank=rank,peer_count=n,peer_window=dates[-21]+' bis '+dates[-1],peer_advantage=scores[t]-center,
                 peer_score=scores[t],peer_note='Lokale Kursentwicklung: Mittel aus 5 und 20 gemeinsamen Tagesintervallen; keine Total-Return- oder EUR-Rendite.')
    return result
