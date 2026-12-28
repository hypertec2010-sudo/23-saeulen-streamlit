"""Read-only technical synopsis on one closed daily basis. No provider calls.

Descriptive synthesis; no new model score, order, gate or profit probability.
Chart zoom, live override prices and cached undated indicator texts are ignored.
"""
from copy import deepcopy
import pandas as pd
from modules.trade_watch import number
from modules.support_map import build_support_map
from modules.chart_markets import daily_frame
from modules.chart_patterns import build_chart_patterns
from modules.pattern_relevance import assess,sort_key
from modules.focus_zones import build_focus_zones,channel_label
from modules.early_reversal import build_early_reversal,rsi_series
from modules.technical_action_indicators import build_technical_action_package

POLICY='chart_summary_v30.21dk'


def _text(value):
    if value is None:return ''
    return ' '.join(str(value).split())[:700]


def _num(value):
    return 'nicht verfügbar' if number(value) is None else f'{float(value):.2f}'.replace('.',',')


def _band(zone,unit=''):
    if not isinstance(zone,dict):return 'nicht belastbar erkannt'
    low,high=number(zone.get('low')),number(zone.get('high'))
    if low is None or high is None or min(low,high)<=0 or high<low:return 'nicht belastbar erkannt'
    return _num(low)+'–'+_num(high)+(' '+unit if unit else '')


def _context_call(builders,name,frame,result):
    callback=(builders or {}).get(name)
    if callback is None:return {},'Kein Tagesbaustein angebunden.'
    try:
        value=callback(frame.copy(deep=True),deepcopy(result))
        if not isinstance(value,dict):return {},'Baustein liefert keinen lesbaren Beleg.'
        return value,''
    except Exception:
        return {},'Baustein auf Tagesbasis nicht berechenbar.'


def _patterns(package,profile):
    active=[];rows=[]
    for p in package.get('patterns',[]):
        relevance=assess(package,p,profile)
        rows.append({'Chartmuster':p.get('name',''), 'Phase':{'forming':'Entsteht','confirmed':'Bestätigt','invalid':'Verworfen','none':'Kein Beleg','blocked':'Nicht prüfbar'}.get(p.get('phase'),'Unklar'),
            'Handelsnähe':relevance['label'],'Einordnung':relevance['reason'],
            'Belegdatum':p.get('confirmed_at') or p.get('structure_known_at') or '',
            'Bestätigungsmarke':relevance.get('threshold')})
        if relevance['eligible']:active.append((p,relevance))
    active.sort(key=lambda item:sort_key(package,item[0],profile))
    return active,rows


def build_summary(result,*,now=None,profile='Kurzfristig',builders=None):
    r=result if isinstance(result,dict) else {};profile=profile if profile in {'Kurzfristig','Swing'} else 'Kurzfristig'
    out=dict(policy=POLICY,available=False,ticker=str(r.get('ticker') or r.get('Ticker') or ''),
        profile=profile,basis_date='',stale=False,headline='Charttechnik derzeit nicht zusammenfassbar',
        lead='',patterns='Muster nicht beurteilbar.',zones='',caution='',next_check='Tagesdaten prüfen.',
        coverage=[],pattern_rows=[],warnings=[],unit='',price=None)
    context=build_support_map(r,now=now)
    if not context.get('available'):
        return dict(out,lead=context.get('reason') or 'Belastbare Tagesdaten fehlen.',
                    warnings=['Fehlende Daten werden nicht als neutrale oder positive Signale behandelt.'])
    source=daily_frame(r['df'],context['market'])
    frame=source.loc[source.index.date<=pd.Timestamp(context['basis_date']).date()].tail(260).copy()
    close=float(frame.Close.iloc[-1]);c=pd.to_numeric(frame.Close,errors='coerce')
    unit='';unit_note='Native Kurseinheit nicht belegt; Zahlen bleiben in der gespeicherten Kurseinheit.'
    try:
        from modules.pie_valuation import native_unit
        raw,_,_,origin=native_unit(r)
        unit=raw+' (Pence)' if raw in {'GBp','GBX'} else raw;unit_note='Kurseinheit: '+unit+' · '+origin
    except (ValueError,TypeError,KeyError):pass
    # Only explicit closed-day context is passed to legacy context callbacks.
    closed=dict(ticker=out['ticker'],df=frame,price=close,ccy=unit,info=deepcopy(r.get('info') or {}))
    for n in (20,50,200):closed['ma'+str(n)]=float(c.tail(n).mean()) if len(c)>=n else None
    context=build_support_map(closed,now=now)
    try:patterns=build_chart_patterns(closed,now=now,daily_context=context)
    except Exception:patterns=dict(available=False,patterns=[],reason='Formationserkennung auf Tagesbasis nicht berechenbar.')
    structures,struct_error=_context_call(builders,'structures',frame,closed)
    try:focus=build_focus_zones(closed,now=now,structure_builder=(lambda f:structures) if structures else None)
    except Exception:focus=dict(available=False,zones=[],reason='Fokus-/Fibonacci-Baustein auf Tagesbasis nicht berechenbar.')
    try:early=build_early_reversal(closed,now=now,daily_context=context,pattern_package=patterns)
    except Exception:early=dict(available=False,label='Nicht beurteilbar',reason='Frühe Drehung auf Tagesbasis nicht berechenbar.')
    try:technical=build_technical_action_package(frame,closed)
    except Exception:technical={}
    active,pattern_rows=_patterns(patterns,profile)
    coverage=[]
    def add(block,text,basis=None):
        coverage.append({'Bereich':block,'Befund':_text(text) or 'Nicht beurteilbar.',
                         'Basis':basis or context['basis_date']})
    ma20,ma50,ma200=(closed['ma'+str(n)] for n in (20,50,200))
    old50=float(c.iloc[-55:-5].mean());slope=ma50-old50
    trend=1 if ma200 is not None and close>ma50>ma200 and slope>0 else -1 if ma200 is not None and close<ma50<ma200 and slope<0 else 0
    trend_text='Kurs über MA50 und MA200; MA50 steigt' if trend==1 else 'Kurs unter MA50 und MA200; MA50 fällt' if trend==-1 else 'MA-Lage gemischt' if ma200 is not None else 'MA200 fehlt; langfristige Einordnung offen'
    add('Trend / MA20, MA50, MA200',trend_text+f'; Schluss {_num(close)}, MA20 {_num(ma20)}, MA50 {_num(ma50)}, MA200 {_num(ma200)}.')
    rsi=rsi_series(c);macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    hist=macd-macd.ewm(span=9,adjust=False).mean()
    rsi_direction='steigt' if rsi.iloc[-1]>rsi.iloc[-2] else 'fällt' if rsi.iloc[-1]<rsi.iloc[-2] else 'unverändert'
    momentum=f'RSI14 {_num(rsi.iloc[-1])} ({rsi_direction}); MACD-Histogramm {"steigt" if hist.iloc[-1]>hist.iloc[-2] else "fällt" if hist.iloc[-1]<hist.iloc[-2] else "unverändert"}, {"positiv" if hist.iloc[-1]>0 else "negativ" if hist.iloc[-1]<0 else "an der Nulllinie"}.'
    add('Momentum / RSI, MACD',momentum)
    atr=number(context.get('atr'));volume=None
    if 'Volume' in frame:
        v=pd.to_numeric(frame.Volume,errors='coerce').tail(21)
        if len(v)==21 and v.map(lambda x:number(x) is not None and x>0).all():volume=float(v.iloc[-1]/v.iloc[:-1].mean())
    add('Volumen / ATR',f'Volumen {(_num(volume)+"× vorheriger 20T-Durchschnitt") if volume is not None else "nicht belastbar"}; ATR14 {_num(atr)} ({_num(atr/close*100 if atr else None)} %).')
    for key,label in [('dmi','DMI / ADX'),('avwap','Anchored VWAP'),('squeeze','TTM-Squeeze'),('gap','Kurslücken')]:
        item=technical.get(key) or {}
        add(label,(_text(item.get('signal'))+' · '+_text(item.get('meaning'))) if item.get('available') else item.get('meaning') or 'Nicht verfügbar.')
    add('Frühe Drehung',_text(early.get('label'))+' · '+_text(early.get('reason')))
    fib=focus.get('fibonacci') or {}
    add('Fibonacci',(_text(fib.get('phase'))+' · '+_text(fib.get('active_zone_text'))+' · '+_text(fib.get('summary'))) if fib.get('available') else fib.get('summary') or focus.get('reason') or 'Kein bestätigter Swing belegt.')
    channel=structures.get('channel') or {}
    add('Trendkanal',channel_label(channel)+' · '+_text(channel.get('quality')) if channel else struct_error or 'Kein belastbarer Kanal erkannt.')
    zones=structures.get('zones') or []
    if not zones:
        # Repeated confirmed low zones remain available without legacy callback.
        zones=context.get('zones') or []
    valid=[z for z in zones if isinstance(z,dict) and number(z.get('low')) is not None and number(z.get('high')) is not None and 0<z['low']<=z['high']]
    supports=sorted([z for z in valid if z['high']<close],key=lambda z:-z['high'])
    resistances=sorted([z for z in valid if z['low']>close],key=lambda z:z['low'])
    inside=[z for z in valid if z['low']<=close<=z['high']]
    support=supports[0] if supports else None;resistance=resistances[0] if resistances else None
    zones_text=('Kurs in der Zone '+_band(inside[0],unit)+'. ' if inside else '')+'Unterstützung '+_band(support,unit)+'; Widerstand '+_band(resistance,unit)+'.'
    add('Unterstützung / Widerstand',zones_text)
    focus_text='Keine gemeinsame Fokus-Zone erkannt.' if focus.get('available') else focus.get('reason') or 'Fokus-Zonen nicht beurteilbar.'
    if focus.get('zones'):
        z=focus['zones'][0];focus_text=f"{z['role']} {_band(z,unit)}; {z['count']} unterschiedliche Signalarten, {abs(z['distance_pct']):.1f} % Abstand."
    add('Fokus-Zonen',focus_text)
    add('Klassische Formationen',('; '.join(p['name']+' · '+('bestätigt' if p['phase']=='confirmed' else 'entsteht') for p,_ in active)) if active else ('Kein noch handelsnahes aktives Muster im gewählten Profil. Ältere/entfernte/verbrauchte Belege nur Hintergrund.' if patterns.get('available') else patterns.get('reason') or 'Muster nicht beurteilbar.'))
    context_packages={}
    # Additional chart contexts are summarized descriptively, never voted as
    # independent positive evidence or promoted to entry permission.
    for key,label,fields in [('wave','Wellen / Swing-Struktur',('wave_readable_status','wave_sequence','summary')),
                              ('candles','Tageskerzen',('pattern','bias','confirmation','reading')),
                              ('setup','Spezialmuster / Bases / VCP',('phase','label','summary')),
                              ('ma_cross','MA-Cross',('summary',)),
                              ('pivots','Klassische Pivot Points',('reason',))]:
        pkg,error=_context_call(builders,key,frame,closed)
        context_packages[key]=pkg
        if key=='pivots' and pkg.get('available'):
            vals=pkg.get('levels') or {};text=' · '.join(k+' '+_num(vals.get(k)) for k in ('PP','S1','R1') if number(vals.get(k)) is not None)
            text+=' · Quellenbasis '+_text(pkg.get('source_date') or pkg.get('source_label'))
        else:text=' · '.join(_text(pkg.get(k)) for k in fields if _text(pkg.get(k)))
        add(label,text or error or 'Kein belastbarer Beleg.')
    # Preserve visibility of the displayed MTF context, with explicit caveat.
    mtf=r.get('multi_timeframe_pkg') or r.get('mtf_context_pkg') or {}
    if isinstance(mtf,dict) and mtf:
        add('Wochen-/Stundenkontext',_text(mtf.get('label'))+' · '+_text(mtf.get('summary')),
            'Separate Anzeige-Zeitebenen; Aktualität nicht hier bestätigt und nicht im Tagesfazit gewertet')
    else:add('Wochen-/Stundenkontext','Keine gemeinsame abgeschlossene Mehrzeitebenen-Basis belegt.','Siehe separate Zeitfenster in den Details; keine Stundenbestätigung unterstellt')
    # Existing risk figures are displayed as separately dated context only.
    crv=number(r.get('technical_crv_now'))
    eligible=False
    try:
        from modules.technical_crv import technical_crv_eligibility
        eligible=bool(technical_crv_eligibility(r).get('now'))
    except (ValueError,TypeError,KeyError):pass
    if crv is not None:
        plan='Analyseplan: Entry '+_num(r.get('technical_crv_entry_reference'))+', Stop '+_num(r.get('technical_crv_stop_now'))+', Ziel '+_num(r.get('technical_crv_target'))+'. '
        add('Umsetzung / CRV',plan+f'CRV jetzt {_num(crv)}, CRV Entry {_num(r.get("technical_crv_entry"))} · '+('als bewertbar markiert' if eligible else 'Szenario / Qualität separat prüfen')+'. Kein Teil des beschreibenden Tagesurteils.','Bestehende Analysebasis; keine neue Entry-Freigabe')
    else:add('Umsetzung / CRV','Kein gesondert bewertbarer CRV-Beleg im Zusammenfassungseingang.','Bestehende operative Technik-Level separat prüfen')
    bulls=[p for p,_ in active if p.get('direction')==1 and p.get('phase')=='confirmed']
    bears=[p for p,_ in active if p.get('direction')==-1 and p.get('phase')=='confirmed']
    dmi_direction=(technical.get('dmi') or {}).get('direction')
    momentum_opposes=(trend>0 and hist.iloc[-1]<0 and hist.iloc[-1]<hist.iloc[-2]) or (trend<0 and hist.iloc[-1]>0 and hist.iloc[-1]>hist.iloc[-2])
    candle_tone=context_packages.get('candles',{}).get('tone')
    counter=[]
    if trend and ((trend>0 and dmi_direction=='bearish') or (trend<0 and dmi_direction=='bullish')):counter.append('DMI zeigt gegen die mittelfristige Trendrichtung')
    if momentum_opposes:counter.append('MACD-Momentum läuft gegen den mittelfristigen Trend')
    if (trend>0 and candle_tone=='bearish') or (trend<0 and candle_tone=='bullish'):counter.append('die letzte Tageskerze zeigt eine Gegenreaktion')
    directions={p.get('direction') for p,_ in active}
    conflict=bool(len(directions)>1 or (trend<0 and bulls) or (trend>0 and bears))
    headline='Widersprüchliches Chartbild' if conflict else 'Aufwärtstrend mit frischem Musterbeleg' if trend>0 and bulls else 'Aufwärtstrend · Bestätigungen prüfen' if trend>0 else 'Abwärtstrend mit Erholungsansätzen' if trend<0 and early.get('state') in {'early','watch'} else 'Abwärtstrend · Stabilisierung abwarten' if trend<0 else 'Gemischtes Chartbild · Bestätigung offen'
    headline_note='Trend oder aktuelle Musterhinweise zeigen unterschiedliche Richtungen; jeweilige Bestätigung beachten.' if conflict else ''
    pending_opposed=[p for p,_ in active if p.get('phase')=='forming' and p.get('direction')*trend<0]
    if pending_opposed:counter.append('ein Gegenmuster entsteht, ist aber noch nicht bestätigt')
    if counter:headline_note+=(' ' if headline_note else '')+'; '.join(counter)+'.'
    next_check='Nächste abgeschlossene Tagesreaktion an Unterstützung und Widerstand prüfen.'
    if active and not conflict:
        p,relevance=active[0];threshold=relevance['threshold'];side='über' if p['direction']==1 else 'unter'
        if p['phase']=='forming':next_check=f"{p['name']} entsteht: Für eine Bestätigung einen abgeschlossenen Tagesschluss {side} {_num(threshold)}{(' '+unit) if unit else ''} samt erforderlichem Struktur-/Volumenbeleg abwarten."
        else:next_check=f"{p['name']} bestätigt: Ob der Kurs {side} {_num(threshold)}{(' '+unit) if unit else ''} bleibt, ist die nächste Beobachtung."
    elif resistance and not conflict:next_check='Tagesschluss an der Widerstandszone '+_band(resistance,unit)+' beobachten; Durchbruch oder Ablehnung ist noch zu prüfen.'
    pattern_text='; '.join(p['name']+' '+('bestätigt' if p['phase']=='confirmed' else 'entsteht') for p,_ in active[:2]) or ('Kein noch handelsnahes aktives Muster im gewählten Profil.' if patterns.get('available') else patterns.get('reason') or 'Muster nicht beurteilbar.')
    if len(active)>2:pattern_text+=f'; {len(active)-2} weitere im Musterdetail.'
    inactive=sum(p['Phase'] in {'Entsteht','Bestätigt'} and p['Handelsnähe'] not in {'Frisch bestätigt','Nahe Bestätigung'} for p in pattern_rows)
    if inactive:pattern_text+=f' {inactive} weitere Belege sind älter, entfernt, unvollständig bestätigt oder bereits gelaufen.'
    context_bits=[]
    if channel:context_bits.append(channel_label(channel))
    if fib.get('available'):context_bits.append('Fibonacci: '+_text(fib.get('active_zone_text')))
    for key,label,fields in [('wave','Swing-Struktur',('wave_readable_status','phase','label')),('candles','Tageskerze',('pattern','confirmation')),('setup','Spezialmuster',('label','phase'))]:
        pkg=context_packages.get(key,{})
        values=[_text(pkg.get(k)) for k in fields if _text(pkg.get(k))]
        if values:context_bits.append(label+': '+(' · '.join(values[:2]) if key!='wave' else values[0]))
    other_context='; '.join(context_bits)
    supplemental=' · '.join(_text((technical.get(k) or {}).get('signal')) for k in ('dmi','avwap','squeeze','gap') if (technical.get(k) or {}).get('available'))
    warnings=[unit_note,'Mehrere verwandte Indikatoren werden nicht als unabhängige Stimmen gezählt. Keine Kauf-/Verkaufsfreigabe.']
    fetched=(r.get('history_metadata') or {}).get('fetched_at') or (frame.attrs.get('chsm_history') or {}).get('fetched_at')
    provisional=False
    if fetched:
        try:
            from modules.trade_watch import utc,session_bounds
            from modules.chart_markets import calendar
            stamp=utc(fetched);current=utc(now);day=pd.Timestamp(context['basis_date']).date()
            if context['market'] in {'US','XETRA'}:
                bounds=session_bounds(day,context['market'])
                end=bounds[1] if bounds else None
            else:end=calendar(context['market'],day.year).schedule.loc[pd.Timestamp(day),'close']
            provisional=end is None or stamp>current or stamp<end+pd.Timedelta(minutes=30)
        except (ValueError,TypeError,KeyError):provisional=True
    warnings.append('Kursabruf: '+str(fetched)+'; Provider-Finalität separat ungeprüft.' if fetched else 'Abrufzeitpunkt fehlt; Provider-Finalität des Tagesbalkens nicht belegt.')
    stale=bool(context.get('stale'))
    if provisional:
        headline='Tagesabschluss nicht gesichert · Kursbeleg prüfen'
        next_check='Abrufzeitpunkt und vollständigen abgeschlossenen Tagesbalken prüfen; daraus noch kein aktuelles Bestätigungssignal ableiten.'
        warnings.append('Der Kursbeleg wurde vor gesichertem Tagesabschluss abgerufen oder enthält einen unbrauchbaren Abrufzeitpunkt.')
    if stale:
        headline='Historischer Chartstand · zuerst Tagesdaten aktualisieren'
        next_check='Aktuelle abgeschlossene Tagesdaten prüfen; historische Muster nicht als frisches Signal behandeln.'
    lead=trend_text+'. '+momentum+' '+_text(early.get('reason'))
    caution=headline_note or ('Widerstand liegt nahe: '+_band(resistance,unit)+'.' if resistance and (resistance['low']/close-1)<=.02 else 'Eine Formation oder Fokus-Zone allein bestätigt keine Trendwende.')
    return dict(out,available=True,basis_date=context['basis_date'],stale=stale,headline=headline,lead=lead,
                patterns=pattern_text,zones=zones_text,caution=caution,next_check=next_check,
                coverage=coverage,pattern_rows=pattern_rows,warnings=warnings,unit=unit,price=close,conflict=conflict,provisional=provisional,supplemental=supplemental,other_context=other_context)


def render_summary(st,result,*,builders=None,now=None,key='analysis',experiment=None):
    st.markdown('### Charttechnik auf einen Blick')
    profile=st.selectbox('Handelsnähe der Muster im Kurzfazit',['Kurzfristig','Swing'],key=key+'_summary_profile')
    package=build_summary(result,now=now,profile=profile,builders=builders)
    st.info(package['headline'])
    st.write(package['lead'])
    if experiment is not None:
        from .single_opportunities import brief
        st.write(brief(experiment,package,'Swing' if profile=='Swing' else 'Kurzfrist'))
    if package['available']:
        st.caption('Abgeschlossene Tagesbasis: '+package['basis_date']+' · Schlussbasis '+_num(package['price'])+(' '+package['unit'] if package['unit'] else ' · Kurseinheit nicht belegt')+' · bis zu 260 Tageskerzen · Musterprofil: '+profile+' · unabhängig vom sichtbaren Chart-Zoom')
        if package.get('supplemental'):st.caption(package['supplemental'])
        if package.get('other_context'):st.caption(package['other_context'])
        for label,name in [('Chartmuster','patterns'),('Wichtige Zonen','zones'),('Zu beachten','caution'),('Nächste Beobachtung','next_check')]:
            st.markdown('**'+label+':** '+package[name])
    with st.expander('Berücksichtigte Werte und Muster im Detail',expanded=False):
        if package['coverage']:st.dataframe(pd.DataFrame(package['coverage']),hide_index=True,use_container_width=True)
        if package['pattern_rows']:st.dataframe(pd.DataFrame(package['pattern_rows']),hide_index=True,use_container_width=True)
        for warning in package['warnings']:st.caption(warning)
    return package
