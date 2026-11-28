"""Explain a saved focus snapshot. No orders, score changes or provider access."""
from modules.trade_watch import number

POLICY='focus_reading_v30.21cy'


def _price(value, currency=''):
    return f'{value:.2f}'.replace('.',',')+(' '+currency if currency else '')


def interpret_focus(package):
    p=package if isinstance(package,dict) else {}
    empty=dict(policy=POLICY,state='unavailable',headline='Fokus-Zonen neu prüfen',
               interesting='Eine vollständige Tagesanalyse laden.',against='Belastbarer Fokus-Beleg fehlt.',
               invalid='Ohne Beleg keine Strukturgrenze ableitbar.',entry='Neue Tagesanalyse abwarten.',
               position='Vorhandenen Positionsplan anhand aktueller Daten prüfen.',zone=None,
               space_now_pct=None,space_after_confirmation_pct=None,counter=None,
               basis_date=p.get('basis_date',''),confirmation=None,invalidation=None)
    if not p.get('available'):
        return empty
    price=number(p.get('price')); chart=p.get('chart') or []
    if price is None or price<=0 or not isinstance(chart,list) or len(chart)<2 or not all(isinstance(c,dict) for c in chart[-2:]):
        return {**empty,'headline':'Tagesreaktion nicht prüfbar'}
    zones=[]
    for z in p.get('zones') or []:
        if not isinstance(z,dict):continue
        lower,upper=number(z.get('low')),number(z.get('high'))
        if lower is not None and upper is not None and 0<lower<=upper:
            zones.append({**z,'low':lower,'high':upper})
    if p.get('stale'):
        return {**empty,'state':'stale','headline':'Datenstand veraltet – zuerst aktualisieren',
                'against':'Historischer Stand '+str(p.get('basis_date') or 'unbekannt')+'.',
                'interesting':'Neue abgeschlossene Tagesdaten prüfen.'}
    if not zones:
        return {**empty,'state':'no_zone','headline':'Kein gemeinsamer technischer Entscheidungsbereich',
                'against':'Keine Fokus-Zone aus mindestens zwei Signalarten belegt.',
                'interesting':'Neue Struktur oder Annäherung an belegte Chartlevel abwarten.'}
    last,prev=({**c,**{k:number(c.get(k)) for k in ('open','high','low','close')}} for c in chart[-2:][::-1])
    if any(c[k] is None or c[k]<=0 for c in (last,prev) for k in ('open','high','low','close')) or last['close']!=price:
        return {**empty,'headline':'Tagesreaktion nicht prüfbar'}
    atr=number(p.get('atr')) or price*.02
    near_pct=min(3.,max(1.,atr/price*100))
    distance=lambda z:0 if z['low']<=price<=z['high'] else min(abs(z['low']/price-1),abs(z['high']/price-1))*100
    def broken(z):
        dates=[str(e.get('date') or '') for e in z.get('evidence',[])]
        return (bool(dates) and all(d and d<=str(prev.get('date','')) for d in dates)
                and number(prev.get('close')) is not None and prev['close']>=z['low'] and price<z['low']
                and distance(z)<=near_pct+1e-9)
    breached=[z for z in zones if broken(z)]
    z=min(breached or zones,key=distance)
    low,high=z['low'],z['high'];currency=p.get('currency','')
    fmt=lambda v:_price(v,currency)
    band=fmt(low)+' bis '+fmt(high)
    buffer=max(price*.001,atr*.1)
    confirmation=high+buffer
    out={**empty,'zone':z,'confirmation':confirmation,'invalidation':low}
    references=[]
    # Full reference list is saved, not just the six displayed confluence zones.
    for e in p.get('references') or []:
        if not isinstance(e,dict):continue
        value=number(e.get('price'))
        if value is not None and value>0 and not low<=value<=high:
            references.append((value,str(e.get('label') or 'Technische Marke')))
    for other in zones:
        if other is not z and other['low']>high:
            references.append((other['low'],'Weitere Fokus-Zone'))
    upper=sorted((v,label) for v,label in references if v>max(price,high))
    counter=upper[0] if upper else None
    if low>price:
        out['space_now_pct']=(low/price-1)*100
    elif counter:
        out['space_now_pct']=(counter[0]/price-1)*100
    if counter:
        out['counter']={'price':counter[0],'label':counter[1]}
        out['space_after_confirmation_pct']=(counter[0]/confirmation-1)*100
    positive=(number(last.get('low')) is not None and number(last.get('high')) is not None
              and number(last.get('open')) is not None and number(prev.get('close')) is not None
              and last['low']<=high and last['high']>=low and price>high
              and price>last['open'] and price>prev['close'])
    if breached:
        state='broken';headline='Zone unterschritten – Stabilisierung nicht bestätigt'
        interesting=f'Erst einen abgeschlossenen Tagesschluss über {fmt(confirmation)} und anschließendes Halten prüfen.'
        against=f'Der Tagesschluss liegt unter dem zuvor belegten Band {band}.'
        entry='Neueinstieg zurückstellen; Rückeroberung und neue Struktur prüfen.'
        position='Strukturbruch mit dem eigenen Positionsplan abgleichen; vorhandenen Stop und Risiko prüfen.'
    elif distance(z)>near_pct+1e-9:
        pct=f'{distance(z):.1f}'.replace('.',',')
        above=low>price
        state='far'
        headline=f'Abwarten: {"Widerstand" if above else "Unterstützung"} noch {pct} % {"oberhalb" if above else "unterhalb"}'
        entry=f'Der nächste {"Widerstandsbereich" if above else "Unterstützungsbereich"} liegt bei {band} – rund {pct} % {"über" if above else "unter"} dem letzten Tagesschluss.'
        interesting=f'Erst wenn der Kurs in die Nähe von {fmt(low if above else high)} {"steigt" if above else "fällt"}, wird die Reaktion an dieser Zone relevant.'
        against='Diese Zone liefert aktuell keinen nahen Einstieg. Ob es vorher eine andere Gelegenheit gibt, lässt sich daraus nicht ableiten.'
        position='Diese weit entfernte Zone allein ist kein Grund, eine bestehende Position zu verändern.'
    elif positive:
        state='reaction';headline='Erste Stabilisierung – weitere Bestätigung abwarten'
        interesting=f'Als Nächstes einen Tagesschluss über {fmt(confirmation)} und anschließendes Halten über {fmt(high)} prüfen.'
        against='Eine einzelne positive Tagesreaktion bestätigt weder einen Trendwechsel noch einen ausführbaren Einstieg.'
        entry='Als Beobachtungskandidat vormerken; frische Einstiegs- und Risikoprüfung nach der Bestätigung.'
        position='Reaktion beobachten und mit dem bestehenden Positionsplan abgleichen; daraus folgt kein automatisches Aufstocken.'
    elif low>price:
        state='resistance';headline='Widerstand nahe – Ausbruch oder Rücksetzer abwarten'
        interesting=f'Einen abgeschlossenen Tagesschluss über {fmt(confirmation)} und anschließendes Halten des Bands {band} prüfen.'
        against=f'Das Band {band} liegt oberhalb des Kurses; bis zur Unterkante bleiben nur {out["space_now_pct"]:.1f} %.'
        entry='Vor einem Einstieg Ausbruch samt Halten oder eine neue Unterstützung nach Rücksetzer abwarten.'
        position='Reaktion am Gegenbereich beobachten; Gewinnsicherung anhand des eigenen Plans prüfen.'
    elif high<price:
        state='support';headline='Unterstützung nahe – Stabilisierung noch offen'
        interesting=f'Bei Rücklauf in {band}: positive Tagesreaktion und anschließenden Schluss über {fmt(confirmation)} prüfen.'
        against='Die Nähe zu einer Zone allein belegt noch keine Kaufreaktion.'
        entry='Rücklauf und Bestätigung abwarten; die Zone allein ist kein Einstieg.'
        position='Halten oder Unterschreiten des Bands beobachten und mit dem eigenen Risikoplan abgleichen.'
    else:
        state='inside';headline='Kurs in der Fokus-Zone – Richtung noch offen'
        interesting=f'Einen abgeschlossenen Tagesschluss über {fmt(confirmation)} und anschließendes Halten prüfen.'
        against=f'Der Kurs liegt im Band {band}; die Ausbruchsrichtung ist noch nicht bestätigt.'
        entry='Abschluss der Tageskerze und bestätigte Richtung abwarten.'
        position='Ausgang aus dem Band beobachten; bestehende Risikoregeln weiter prüfen.'
    out.update(state=state,headline=headline,interesting=interesting,against=against,entry=entry,position=position,
               invalid=f'Ein abgeschlossener Tagesschluss unter {fmt(low)} spricht gegen die bullische Stabilisierung an diesem Band. Das ist eine Strukturreferenz, kein persönlicher Stop.')
    if state=='far':
        # A distant area is context, not an active trade scenario. Keep future
        # breakout/stop/counter calculations out of both prose and reading data.
        out.update(invalid='',confirmation=None,invalidation=None,counter=None,
                   space_now_pct=None,space_after_confirmation_pct=None)
        return out
    if price<low and state!='broken':
        out['invalid']=f'Erst nach bestätigter Rückeroberung: Ein späterer Tagesschluss unter {fmt(low)} würde gegen die bullische Ausbruchsidee sprechen. Aktuell ist sie noch nicht bestätigt; kein persönlicher Stop.'
    elif state=='broken':
        out['invalid']=f'Die bullische Stabilisierung am Band ist mit dem Tagesschluss unter {fmt(low)} bereits nicht bestätigt. Eine neue Rückeroberung müsste separat geprüft werden; kein persönlicher Stop.'
    if counter:
        room=out['space_after_confirmation_pct']
        out['against']+=f' Nächste Gegenmarke: {counter[1]} bei {fmt(counter[0])}; ab Bestätigungsmarke verbleiben {room:.1f} %.'
        if room<=max(.5,atr/price*100*.5):
            out['against']+=' Geringer Spielraum; selbst ein Bruch bestätigt damit keinen geeigneten Tradeplan.'
    else:
        out['against']+=' Keine weitere Gegenmarke in den gespeicherten Belegen verfügbar; der Spielraum ist unbekannt.'
    return out


def reading_brief(package):
    return interpret_focus(package)['headline']


def attach_focus_readings(frame):
    if frame is None or frame.empty:
        return frame
    out=frame.copy()
    out['Fokus-Lesart']=[reading_brief(row.get('__focus_zones')) for row in out.to_dict('records')]
    return out
