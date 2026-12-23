"""Independent closed-day early reversal hints. No orders or admission changes.

Initial explicit heuristics, not calibrated hit probabilities. Price, momentum,
volume and reversal-pattern families count once each. Oversold alone is never
positive evidence. All calculations use the existing validated daily frame.
"""
import pandas as pd
from modules.trade_watch import number
from modules.chart_markets import daily_frame
from modules.support_map import build_support_map

POLICY='early_reversal_v30.21da'
LABELS={'none':'⚪ Kein Drehhinweis','weak':'🔴 Weiter schwach',
        'watch':'🟡 Erste Stabilisierung','early':'🟢 Frühe Drehung',
        'extended':'🟠 Erholung weit gelaufen','stale':'⚪ Tagesdaten veraltet',
        'unavailable':'⚪ Nicht prüfbar'}


def rsi_series(close):
    delta=close.diff()
    gain=delta.clip(lower=0).rolling(14,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).rolling(14,min_periods=14).mean()
    values=100-100/(1+gain/loss.where(loss>0))
    values=values.mask((loss==0)&(gain>0),100.)
    return values.mask((loss==0)&(gain==0),50.)


def _empty(reason='Neu scannen, um frühe Drehhinweise zu prüfen.'):
    return dict(policy=POLICY,available=False,state='unavailable',label=LABELS['unavailable'],
                reason=reason,basis_date='',market='',families=[],evidence=[],warnings=[],
                metrics={},confirmation=None,invalidation=None,next_check='Neue Tagesdaten prüfen.',
                trend_context='Trend nicht prüfbar',currency='',pattern_names=[])


def build_early_reversal(result, *, now=None, daily_context=None, pattern_package=None):
    r=result if isinstance(result,dict) else {}
    context=daily_context if isinstance(daily_context,dict) and daily_context.get('ticker')==str(r.get('ticker') or r.get('Ticker') or '').strip().upper() else build_support_map(r,now=now)
    if not context.get('available'):
        out=_empty(context.get('reason') or 'Tagesbasis fehlt.')
        if context.get('ohlc_diagnostics'):
            from copy import deepcopy
            out['ohlc_diagnostics']=deepcopy(context['ohlc_diagnostics'])
            out['next_check']='Betroffene historische Kerzen prüfen; keine verlässliche Frühindikation aus dieser Historie.'
        return out
    source=daily_frame(r['df'],context.get('market','US'))
    f=source.loc[source.index.date<=pd.Timestamp(context['basis_date']).date()].tail(260).copy()
    c=pd.to_numeric(f.Close,errors='coerce');o=pd.to_numeric(f.Open,errors='coerce')
    h=pd.to_numeric(f.High,errors='coerce');l=pd.to_numeric(f.Low,errors='coerce')
    price=float(c.iloc[-1]);atr=float(context['atr'])
    ema10=c.ewm(span=10,adjust=False,min_periods=10).mean()
    ma50=c.rolling(50).mean();rsi=rsi_series(c)
    macd=c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    hist=macd-macd.ewm(span=9,adjust=False,min_periods=9).mean()
    drawdown=(float(h.tail(20).max())-price)/float(h.tail(20).max())*100
    below50=price<float(ma50.iloc[-1]);falling50=float(ma50.iloc[-1])<float(ma50.iloc[-6])
    weak_context=below50 or falling50 or drawdown>=8
    positive=price>float(o.iloc[-1]) and price>float(c.iloc[-2])
    span=max(float(h.iloc[-1]-l.iloc[-1]),1e-9)
    lower_wick=(min(price,float(o.iloc[-1]))-float(l.iloc[-1]))/span
    close_location=(price-float(l.iloc[-1]))/span
    price_hint=positive and (l.iloc[-1]>=l.iloc[-2] or (lower_wick>=.4 and close_location>=.65))
    previous_high=float(h.iloc[-6:-1].max())
    high_break=positive and price>previous_high
    crosses=(c>ema10)&(c.shift()<=ema10.shift())
    ema_reclaim=bool(crosses.tail(3).any() and (c.tail(2)>ema10.tail(2)).all() and positive)
    price_break=high_break or ema_reclaim
    momentum_rsi=bool(rsi.iloc[-1]>=35 and rsi.iloc[-1]>rsi.iloc[-2] and rsi.tail(5).min()<40 and rsi.iloc[-1]-rsi.tail(5).min()>=5)
    momentum_macd=bool(hist.iloc[-1]>hist.iloc[-2]>hist.iloc[-3] and hist.iloc[-1]-hist.iloc[-3]>=.03*atr and hist.tail(5).min()<0)
    # Divergence uses only strict low pivots already confirmed by three bars.
    pivots=[i for i in range(max(14,len(f)-45),len(f)-3)
            if l.iloc[i]<min(l.iloc[i-3:i].min(),l.iloc[i+1:i+4].min())]
    divergence=False
    if len(pivots)>=2:
        a,b=pivots[-2:]
        divergence=bool(b-a>=5 and len(f)-1-b<=14 and l.iloc[b]<l.iloc[a]*.995
                        and number(rsi.iloc[a]) is not None and number(rsi.iloc[b]) is not None
                        and rsi.iloc[b]>=rsi.iloc[a]+5 and rsi.iloc[-1]>=rsi.iloc[b])
    vol_ratio=None
    if 'Volume' in f:
        volume=pd.to_numeric(f.Volume,errors='coerce').tail(21)
        if len(volume)==21 and volume.map(lambda v:number(v) is not None and v>0).all():
            vol_ratio=float(volume.iloc[-1]/volume.iloc[:-1].mean())
    volume_hint=bool(positive and vol_ratio is not None and vol_ratio>=1.3)
    from modules.chart_patterns import POLICY as PATTERN_POLICY
    if pattern_package is None:
        from modules.chart_patterns import build_chart_patterns
        pattern_package=build_chart_patterns(r,now=now,daily_context=context)
    patterns=[]
    if (isinstance(pattern_package,dict) and pattern_package.get('policy')==PATTERN_POLICY and pattern_package.get('ticker')==context['ticker']
            and pattern_package.get('basis_date')==context['basis_date'] and pattern_package.get('available')):
        dates=list(f.index.date)
        for p in pattern_package.get('patterns',[]):
            if p.get('kind') not in {'double_bottom','inverse_head_shoulders'} or p.get('projection_touched'):continue
            if p.get('phase')=='forming':
                line=number(p.get('boundary_now'));pad=number(p.get('confirmation_buffer'))
                if line is not None and pad is not None and abs((line+pad)/price-1)*100<=3:
                    patterns.append((p['name'],'entsteht · nahe Bestätigungslinie'))
            elif p.get('phase')=='confirmed' and p.get('confirmed_at'):
                try:
                    day=pd.Timestamp(p['confirmed_at']).date()
                    if day<=dates[-1] and sum(d>day for d in dates)<=5:patterns.append((p['name'],'frisch bestätigt'))
                except (ValueError,TypeError):pass
    families=[];evidence=[]
    def add(family,text):
        if family not in families:families.append(family)
        evidence.append(dict(family=family,text=text,date=context['basis_date']))
    if price_hint or price_break:
        add('Kurs','Schluss über vorherigem 5-Tage-Hoch' if high_break else 'EMA10: zwei Schlüsse über EMA10 nach frischer Rückeroberung' if ema_reclaim else 'Positive Tagesreaktion mit höherem Tagestief oder deutlichem unteren Docht')
    if momentum_rsi:add('Momentum','RSI14 erholt sich aus einem schwachen Bereich')
    if momentum_macd:add('Momentum','MACD-Histogramm zeigt seit zwei Tagen weniger Abwärtsdruck')
    if divergence:add('Momentum','Tieferes bestätigtes Kurstief bei höherem RSI14')
    if volume_hint:add('Volumen',f'Positive Tageskerze mit {vol_ratio:.2f}× vorherigem 20-Tage-Volumen')
    for name,phase in patterns:add('Umkehrmuster',name+' · '+phase)
    new_low=price<float(c.iloc[-21:-1].min())-.1*atr and price<float(c.iloc[-2])
    extended=(price-float(ema10.iloc[-1])>2*atr or (price-float(c.iloc[-4])>3*atr and (price/c.iloc[-4]-1)*100>=6))
    if new_low:state='weak';reason='Neues 20-Tage-Schlusstief; noch keine belastbare Stabilisierung.'
    elif not weak_context:state='none';reason='Kein frischer Wendepunkt nach Schwäche; bestehende Trendbewertung beachten.'
    elif 'Kurs' in families and len(families)>=2:
        if extended:state='extended';reason='Erholung bereits weit vom kurzfristigen Durchschnitt entfernt.'
        elif price_break and len(families)>=3:state='early';reason='Kursbestätigung und mindestens drei unterschiedliche Hinweisarten.'
        else:state='watch';reason='Erste Kursreaktion mit zusätzlichem Hinweis; weitere Bestätigung fehlt.'
    else:state='none';reason='Noch keine gemeinsame Kurs- und Zusatzbestätigung.'
    trend='Erholung im Abwärtstrend' if below50 and falling50 else 'Mittelfristiger Trend noch schwach' if below50 or falling50 else 'Rücklauf im Aufwärtstrend'
    confirmation=previous_high if high_break else float(ema10.iloc[-1]) if ema_reclaim else max(previous_high,float(ema10.iloc[-1]))
    prefix='Halten über' if price>confirmation else 'Tagesschluss über'
    fmt=lambda x:f'{x:.2f}'.replace('.',',')
    warnings=[]
    if below50 or falling50:warnings.append('Eine Gegenbewegung kann trotz schwacher Hauptampel auftreten; ein Trendwechsel ist damit nicht bestätigt.')
    if vol_ratio is None:warnings.append('Volumen nicht prüfbar; kein positiver Volumenbeleg.')
    if number(r.get('days_earn')) is not None and 0<=float(r['days_earn'])<=7 and r.get('has_upcoming_earnings'):
        warnings.append('Earnings innerhalb von sieben Tagen separat prüfen.')
    focus=r.get('focus_zones_pkg') or {}
    if isinstance(focus,dict):
        nearby=[z for z in focus.get('zones',[]) if number(z.get('low')) is not None and price<z['low']<=price*1.02]
        if nearby:warnings.append('Widerstandsbereich nahe oberhalb des Kurses; verbleibenden Spielraum prüfen.')
    out=dict(policy=POLICY,available=True,state=state,label=LABELS[state],reason=reason,
        basis_date=context['basis_date'],market=context.get('market',''),families=families,evidence=evidence,
        warnings=warnings,trend_context=trend,currency=context.get('currency',''),pattern_names=[n for n,_ in patterns],
        metrics=dict(rsi14=number(rsi.iloc[-1]),macd_hist=number(hist.iloc[-1]),volume_ratio=vol_ratio,
                     ema10=float(ema10.iloc[-1]),ma50=float(ma50.iloc[-1]),drawdown20_pct=drawdown,
                     price=price,price_break=bool(price_break),recent_decline=bool(weak_context)),
        confirmation=confirmation,invalidation=float(l.tail(5).min()),
        next_check=prefix+' '+fmt(confirmation)+(' '+context.get('currency','') if context.get('currency') else '')+' prüfen; Tief der letzten fünf Tage als Strukturreferenz beobachten.')
    if context.get('stale'):
        out.update(state='stale',label=LABELS['stale'],reason='Abgeschlossene Tagesbasis veraltet; historische Hinweise sind keine aktuelle Frühindikation.',
                   next_check='Tagesdaten aktualisieren.',confirmation=None,invalidation=None)
        if context.get('missing_tail_dates'):
            out['reason']=context['reason']
            out['missing_tail_dates']=list(context['missing_tail_dates'])
    return out


def fields(package):
    p=package if isinstance(package,dict) and package.get('policy')==POLICY else _empty()
    texts={'Kurs':'Kurs erholt sich','Momentum':'Momentum bessert sich','Volumen':'Kaufvolumen erhöht','Umkehrmuster':'Umkehrmuster nahe/aktiv'}
    brief=' · '.join(texts[f] for f in p.get('families',[]) if f in texts)
    if p.get('state') in {'none','weak','stale','unavailable','extended'}:brief=p.get('reason','')
    return {'Frühe Drehung':p.get('label',LABELS['unavailable']),'Früh-Grund':brief,
            'Früh-Kontext':p.get('trend_context',''),'Früh-Prüfmarke':p.get('next_check','')}


def attach_fields(frame):
    if frame is None or frame.empty:return frame
    out=frame.copy()
    for key in ('Frühe Drehung','Früh-Grund','Früh-Kontext','Früh-Prüfmarke'):
        out[key]=[fields(row.get('__early_reversal'))[key] for row in out.to_dict('records')]
    return out


def early_candidates(frame):
    if frame is None or frame.empty or 'Frühe Drehung' not in frame:return frame.iloc[:0].copy() if isinstance(frame,pd.DataFrame) else pd.DataFrame()
    return frame[frame['Frühe Drehung'].astype(str).str.startswith(('🟡','🟢'))].copy()
