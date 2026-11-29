"""Closed-day price confluence. Pure calculations, no provider or trade admission."""
import numpy as np
import pandas as pd
from modules.support_map import build_support_map
from modules.trade_watch import number

POLICY = 'focus_zones_v30.21cw'


def daily_basis(result, now=None):
    context = build_support_map(result, now=now)
    if not context.get('available'):
        return None, context
    from modules.chart_markets import daily_frame
    source = daily_frame(result['df'], context.get('market','US'))
    return source.loc[source.index.date <= pd.Timestamp(context['basis_date']).date()].tail(260).copy(), context


def pivots(frame, *, alternate=True):
    points = []
    for i in range(3, len(frame)-3):
        h, l = float(frame.High.iloc[i]), float(frame.Low.iloc[i])
        high = h > max(frame.High.iloc[i-3:i].max(), frame.High.iloc[i+1:i+4].max())
        low = l < min(frame.Low.iloc[i-3:i].min(), frame.Low.iloc[i+1:i+4].min())
        if high == low:
            continue
        point = (i, h if high else l, 'high' if high else 'low')
        if alternate and points and points[-1][2] == point[2]:
            if (high and h >= points[-1][1]) or (low and l <= points[-1][1]):
                points[-1] = point
        else:
            points.append(point)
    return points


def fibonacci(result, now=None):
    frame, context = daily_basis(result, now)
    out = dict(policy=POLICY, available=False, label='n/a', phase='Nicht belastbar', levels=[], extensions=[],
               zones=[], drivers=[], confirmation_drivers=[], confirmation_label='nicht geprüft', confirmation_score=0,
               confirmation_text='Keine bestätigte Swing-Folge.', confirmation_action='Bestätigten Swing abwarten.',
               summary='Keine bestätigte Swing-Folge.', action_hint='Nicht aus Fibonacci handeln.',
               active_zone_text='n/a', swing_low='n/a', swing_high='n/a', is_score_relevant=False,
               basis_date=context.get('basis_date', ''), stale=bool(context.get('stale')))
    if frame is None:
        out['summary'] = context.get('reason', out['summary'])
        return out
    points = pivots(frame)
    pairs = [(a,b) for a,b in zip(points, points[1:])
             if b[0]-a[0] >= 5 and abs(b[1]/a[1]-1) >= .03]
    if not pairs:
        return out
    a,b = pairs[-1]
    # A confirmed shallow correction does not replace its larger impulse.
    # Both choices are known only after the endpoint's three right-hand bars.
    if len(pairs)>=2:
        previous=pairs[-2]
        if previous[1]==a and abs(b[1]-a[1])<=.618*abs(previous[1][1]-previous[0][1]):
            a,b=previous
    direction = 1 if a[2] == 'low' else -1
    price = float(frame.Close.iloc[-1]); span = abs(b[1]-a[1])
    if (direction == 1 and price < a[1]) or (direction == -1 and price > a[1]):
        out['summary'] = 'Letzter bestätigter Swing am Ursprung gebrochen; neue Struktur abwarten.'
        return out
    fmt = lambda v: f'{v:.2f}'.replace('.', ',')
    levels = []
    for ratio in (.236, .382, .5, .618, .786):
        value = b[1] - direction*span*ratio
        distance = (price/value-1)*100
        levels.append({'Level':f'{ratio*100:.1f}%', 'Kurszone':value, 'Abstand_%':round(distance,2),
                       'Lage':'am Kurs' if abs(distance)<=1 else 'unter Kurs' if distance>0 else 'über Kurs',
                       'Lesart':'Bestätigte Swing-Anker; Kursreaktion abwarten.'})
    nearest = min(levels,key=lambda x:abs(x['Abstand_%']))
    near = abs(nearest['Abstand_%']) <= 1.25
    prev = frame.iloc[-2]; last = frame.iloc[-1]
    reaction = (last.Close > last.Open and last.Close > prev.Close) if direction==1 else (last.Close < last.Open and last.Close < prev.Close)
    # Existing operational consumers interpret confirmation as bullish. A bearish
    # swing must never enter their positive Fibonacci evidence by label matching.
    score = 45 if near and reaction and direction==1 else 24 if near and direction==1 else 0
    confirmation = 'erste Bestaetigung' if score==45 else 'Reaktion unvollstaendig' if score else 'nur beobachten'
    start_date=frame.index[a[0]].date().isoformat(); end_date=frame.index[b[0]].date().isoformat()
    anchor_confirmed=frame.index[b[0]+3].date().isoformat()
    known_date=frame.index[max(b[0],pairs[-1][1][0])+3].date().isoformat()
    out.update(available=True, direction=direction, label='Pullback-Zone' if direction==1 else 'Abwärtsswing',
               phase='Bestätigter Aufwärtsswing' if direction==1 else 'Bestätigter Abwärtsswing',
               swing_low=min(a[1],b[1]),swing_high=max(a[1],b[1]), anchor_start=start_date,anchor_end=end_date,
               structure_known_at=known_date, anchor_confirmed_at=anchor_confirmed, anchor_start_price=a[1], anchor_end_price=b[1], levels=levels,
               extensions=[{'Extension':f'{r*100:.1f}%', 'Kurszone':a[1]+direction*span*r} for r in (1.272,1.618)],
               summary=f'Bestätigter {"Aufwärts" if direction==1 else "Abwärts"}swing {start_date} bis {end_date}; bekannt seit {known_date}.',
               active_zone_text=f"{nearest['Level']} bei {fmt(nearest['Kurszone'])}",
               action_hint='Reaktion am Preisband prüfen; ein Level allein bestätigt keinen Einstieg.',
               confirmation_label=confirmation, confirmation_score=score, confirmation_near_zone=near,
               confirmation_text='Erste bullische Kursreaktion an der Zone.' if score==45 else 'Weitere Kursbestätigung abwarten.',
               confirmation_action='Tagesschluss, Volumen und Struktur prüfen.',
               plain_hint='Drei abgeschlossene Kerzen rechts bestätigen jeden Anker. Keine Gewinnwahrscheinlichkeit.',
               drivers=[f'Anker: {start_date} → {end_date}',f'Beleg bekannt seit {known_date}'])
    return out


def channel_label(channel):
    return {'uptrend':'Aufwärtskanal','downtrend':'Abwärtskanal','sideways':'Seitwärtskanal'}.get((channel or {}).get('type'),'Trendkanal')


def merge_levels(levels, price, atr):
    """Bound diameter, not adjacent chaining; count distinct evidence families."""
    width = min(price*.015, max(price*.005, atr*.35))
    groups=[]
    for item in sorted(levels,key=lambda x:x['price']):
        if not groups or item['price']-groups[-1][0]['price'] > width:
            groups.append([item])
        else:
            groups[-1].append(item)
    zones=[]
    for group in groups:
        families=sorted({x['family'] for x in group})
        if len(families)<2:
            continue
        low=min(x['price'] for x in group); high=max(x['price'] for x in group)
        pad=min(price*.0025,atr*.1)
        low-=pad;high+=pad
        distance=0 if low<=price<=high else (low/price-1)*100 if price<low else (high/price-1)*100
        role='Am Kurs' if low<=price<=high else 'Unterstützungsbereich' if high<price else 'Widerstandsbereich'
        zones.append(dict(low=low,high=high,families=families,count=len(families),evidence=group,
                          distance_pct=distance,role=role,
                          action='Stabilisierung und Schluss zurück über dem Band abwarten; Schluss darunter schwächt die Zone.'
                          if high<price else 'Schluss über dem Band und anschließendes Halten prüfen; Ablehnung beachten.'
                          if low>price else 'Reaktion am Band offen; nächsten abgeschlossenen Tagesschluss abwarten.'))
    return sorted(zones,key=lambda z:(abs(z['distance_pct']),-z['count']))[:6]


def build_focus_zones(result, *, now=None, structure_builder=None):
    frame, context = daily_basis(result,now)
    out=dict(policy=POLICY,available=False,zones=[],basis_date=context.get('basis_date',''),
             stale=bool(context.get('stale')),reason=context.get('reason',''),chart=[])
    if frame is None:
        return out
    price=float(frame.Close.iloc[-1]); atr=float(context['atr']); evidence=[]
    add=lambda family,value,label,date: evidence.append(dict(family=family,price=float(value),label=label,date=date))
    pts=pivots(frame, alternate=False)
    # S/R touch separation and bounded price clustering on confirmed pivots.
    groups=[]
    for p in sorted(pts,key=lambda p:p[1]):
        if not groups or p[1]/groups[-1][0][1]>1.015:groups.append([p])
        else:groups[-1].append(p)
    for group in groups:
        tests=[]
        for point in sorted(group):
            if not tests or point[0]-tests[-1][0]>=6:tests.append(point)
        if len(tests)>=2:
            add('S/R',sum(p[1] for p in tests)/len(tests),f'S/R · {len(tests)} getrennte Tests',frame.index[tests[-1][0]+3].date().isoformat())
    fib=fibonacci(result,now=now)
    for level in fib['levels']:
        add('Fibonacci',level['Kurszone'],f"Fib {level['Level']}",fib['structure_known_at'])
    for n in (20,50,200):
        if len(frame)>=n:add('Durchschnitt',frame.Close.tail(n).mean(),f'MA{n}',context['basis_date'])
    if structure_builder is not None:
        structures=structure_builder(frame)
        channel=structures.get('channel') or {}
        if channel and channel.get('type')!='sideways':
            for side in ('lower','upper'):
                value=channel['slope']*(len(frame)-1)+channel[side+'_intercept']
                if number(value) is not None and value>0:
                    add('Kanal',value,channel_label(channel)+(' unten' if side=='lower' else ' oben'),context['basis_date'])
    # Each currently open gap is a price reference, including older ones in 60d.
    for i in range(max(1,len(frame)-60),len(frame)):
        prev,last=frame.iloc[i-1],frame.iloc[i]
        if last.Open>prev.High and (last.Open/prev.High-1)>=.006 and frame.Low.iloc[i:].min()>prev.High:
            add('Gap',prev.High,'Offenes Aufwärtsgap · Unterkante',frame.index[i].date().isoformat())
        elif last.Open<prev.Low and (1-last.Open/prev.Low)>=.006 and frame.High.iloc[i:].max()<prev.Low:
            add('Gap',prev.Low,'Offenes Abwärtsgap · Oberkante',frame.index[i].date().isoformat())
    from modules.chart_patterns import build_chart_patterns
    for p in build_chart_patterns(result,now=now,daily_context=context)['patterns']:
        if p['phase'] in ('forming','confirmed') and number(p.get('boundary_now')) is not None:
            add('Formation',p['boundary_now'],p['name']+' · Bestätigungsgrenze',p['structure_known_at'])
    zones=merge_levels(evidence,price,atr)
    chart=[dict(date=idx.date().isoformat(),open=float(row.Open),high=float(row.High),low=float(row.Low),close=float(row.Close)) for idx,row in frame.tail(120).iterrows()]
    out.update(available=True,zones=zones,price=price,currency=context.get('currency',''),chart=chart,
               fibonacci=fib,atr=atr,references=evidence,reason='Mindestens zwei unterschiedliche Signalarten im engen Preisband; keine Trade-Freigabe oder Gewinnwahrscheinlichkeit.')
    return out


def focus_brief(package):
    if not isinstance(package,dict) or package.get('policy')!=POLICY:return 'Neu scannen'
    if not package.get('available'):return 'Nicht berechenbar'
    prefix='Alter Stand · ' if package.get('stale') else ''
    if not package['zones']:return prefix+'Keine gemeinsame Fokus-Zone'
    z=package['zones'][0]
    return prefix+f"{z['role']} {z['low']:.2f}–{z['high']:.2f} · {z['count']} Signalarten · {z['distance_pct']:+.1f} %"
