"""Read-only dashboard over a single completed snapshot. No provider access."""
from hashlib import sha256
from statistics import median
import pandas as pd
from . import candidate_radar as radar, radar_scores, trading_scores as ts
from . import radar_weighting as weights
from .watch_quality import MIN_ENTRY_RR
from . import radar_combined as mix
from collections import Counter
from . import phase_ui, phase_one

LISTS=['Alle Chancen','⚡ Kurzfrist','📈 Swing','🚀 Größte Verbesserung','🔄 Frühe Trendwende']
SECTIONS=['Chancen','Marktsignale','Chartmuster','Erfolgskontrolle','Diagnose & Export']
WHY=['Momentum','Drehimpuls','Mehrere Signale','Chartformation','Kaufdruck','Unterstützung',
     'Aufwärtstrend','Relative Stärke','Timing und CRV']


def fmt(n):
    if n is None:return 'offen'
    # Avoid suggesting a threshold has been reached by rounding up.
    if n<MIN_ENTRY_RR and round(n,2)>=MIN_ENTRY_RR:return '<1,50'
    if n<1 and round(n,2)>=1:return '<1,00'
    return f'{n:.2f}'.replace('.',',')


def ratios(full):
    pkg=full.get('rr_package') or {}
    now=radar.number(pkg.get('crv_now',full.get('crv'))) if pkg.get('crv_now_eligible') is True else None
    entry=radar.number(pkg.get('crv_entry')) if pkg.get('crv_entry_eligible') is True else None
    return now,entry


def reason(s,name,signals):
    values=s.get('parts',{}).get(name,[])
    contributions=sorted(((v-50)*w,i) for i,(v,w) in enumerate(zip(values,ts.W[name])) if v is not None)
    labels=[x['kind'] for x in signals[:1]]
    for value,i in reversed(contributions):
        if value>0 and i!=2 and len(labels)<2:labels.append(WHY[i])
    return ' + '.join(labels) or 'Keine klare Stärke'


def classify(row):
    f,s,name=row['full'],row['score'],row['name']
    if not row['fresh']:return '⚫ Historisch','Scan aktualisieren'
    if row['failed']:return '⚫ Unvollständig','Vollanalyse fehlgeschlagen'
    if f.get('gates') or f.get('status')==radar.BLOCKED:
        return '🔴 Gesperrt',next(iter(f.get('gates') or []),'Prüfung gesperrt')
    if not s:return '⚫ Daten fehlen','Tagesbasis prüfen'
    audit=f.get('chart_audit') or {}
    if audit.get('phase') in ('invalid','missed','unsuitable','blocked'):
        from .watch_setups import PHASES
        return ('🔴 Gesperrt' if audit['phase'] in ('invalid','blocked') else '🟠 Vorsicht'),PHASES[audit['phase']]
    if row['over']:return '🟠 Überdehnt','Über der Entry-Zone oder vom Trend entfernt'
    rr=row['rr']
    if rr is not None and rr<1:
        return '🟠 Eng','Kein positiver Zielraum' if rr<=0 else 'Zielraum kleiner als Risiko'
    if row['turn']:return '🔵 Drehversuch','Trend noch schwach'
    if s[name]<60:return '⚪ Neutral','Kein starkes Gesamtbild'
    if not f:return '🟡 Vorscan','Vollanalyse fehlt'
    if rr is None:return '🟡 Beobachten','Technisches CRV offen'
    if rr<MIN_ENTRY_RR:return '🟡 Beobachten','CRV unter 1,5R'
    if row['model'] is not None and row['model']<MIN_ENTRY_RR:
        return '🟡 Beobachten','Enger Raum bis Widerstand'
    if audit.get('phase')=='ready' and audit.get('rr_allowed') is not True:
        return '🟡 Beobachten','Wächter-CRV zu klein oder offen'
    if f.get('status')!=radar.READY or not f.get('valid_setup'):
        return '🟡 Abwarten','Einstieg noch nicht bestätigt'
    if row['distance'] is None or row['distance']<0:
        return '🟡 Abwarten','Entry-Zone prüfen'
    if s[name]<75 or s['coverage'][name]<100:
        return '🟡 Beobachten','Teilbewertung' if s['coverage'][name]<100 else 'Score unter 75'
    if s[name]>=85 and row['groups']>=2:return '🟣 Sehr hoch','Mehrere Signalgruppen'
    return '🟢 Prüfen','Frischen Live-Scan prüfen'


def rank(payload,rows,now,fresh,mode=LISTS[0]):
    lights={x['ticker']:x for x in payload.get('preselection',[])}
    finals={x['ticker']:x for x in rows}
    failed={x['ticker'] for x in payload.get('errors',[])}
    out=[]
    for t in dict.fromkeys([*finals,*lights]):
        f=finals.get(t,{})
        light=lights.get(t,{})
        # A failed or outdated full check is never promoted from the preview.
        s=radar_scores.current(f or light,now,fresh)
        if s and s.get('ticker')!=t:s={}
        delta=s.get('delta',{})
        name=max(ts.W,key=lambda n:s.get(n,-1))
        if mode in LISTS[1:3]:name=mode.split()[-1]
        if mode==LISTS[3]:
            name=max(ts.W,key=lambda n:delta.get(n,0))
            if delta.get(name,0)<=0:continue
        if mode==LISTS[4]:name='Kurzfrist'
        if mode!=LISTS[0] and not s:continue
        parts=s.get('parts',{}).get(name,[])
        turn=mix.turning(parts)
        if mode==LISTS[4] and not turn:continue
        evidence=s.get('evidence',{}).get(name,{})
        signals=evidence.get('signals',[])
        if not signals and s and not f:
            signals=weights.representatives(light,weights.FIELDS[name])
        current,entry=ratios(f)
        dist=radar.number(f.get('entry_distance_pct'))
        model=radar.number(s.get('rr',{}).get(name))
        rr,basis=(entry,'Entry') if dist is not None and dist<0 else (current,'Jetzt')
        if not f:rr,basis=model,'Modell'
        over=(dist is not None and dist>0) or 'oberhalb' in str((f.get('rr_package') or {}).get('entry_position','')).lower() or 'über entry' in str((f.get('rr_package') or {}).get('entry_position','')).lower() or s.get('penalty',{}).get(name,0)>0
        row=dict(ticker=t,score=s,full=f,light=light,failed=t in failed,fresh=fresh,name=name,
                 rr=rr,basis=basis,model=model,groups=len(signals),distance=dist,over=over,
                 evidence=evidence,turn=turn,why=reason(s,name,signals) if s else '–')
        row['lamp'],row['note']=classify(row)
        out.append(row)
    def order(x):
        s,n=x['score'],x['name']
        primary=s.get(n,-1)
        if mode==LISTS[3]:primary=s['delta'][n]
        if mode==LISTS[4]:primary=s['parts'][n][1]
        return (not bool(s),x['lamp'].startswith(('🔴','⚫')),-primary,-s.get(n,-1),-x['groups'],x['ticker'])
    return sorted(out,key=order)


def pattern_label(light, fresh=True):
    from .chart_patterns import PHASES
    evidence = light.get('chart_patterns') or {}
    if not evidence.get('available'):
        return 'Nicht prüfbar'
    labels = [('▲ ' if p['direction']==1 else '▼ ') + p['name'] + ' · ' + PHASES[p['phase']]
              for p in evidence['patterns'] if p['phase'] in ('forming','confirmed')]
    return ('Historisch · ' if not fresh or evidence.get('stale') else '') + (' / '.join(labels) or '–')


def table_row(x):
    s=x['score']
    return {'Aktie':x['ticker'],'Chance':x['lamp'],'Kurzfrist':ts.label(s,'Kurzfrist'),
            'Swing':ts.label(s,'Swing'),'Warum':x['why'],
            'Marktsignale':phase_one.label(x['light'].get('phase_one',{})) if s and not x['failed'] else '–',
            'Chartmuster':pattern_label(x['light'],x.get('fresh',True)),
            'CRV':(fmt(x['rr'])+' '+x['basis']) if s and x['rr'] is not None else '–',
            'Fokus':x['name'] if s else '–','Einordnung':x['note'],
            'Prüfung':'Fehler' if x['failed'] else 'Voll' if x['full'] else 'Light',
            'Entry Δ %':x['distance'] if s else None,
            'Vorauswahl':x['light'].get('selection_reason') or '–'}


def detail(st,x):
    f,s,n=x['full'],x['score'],x['name']
    st.subheader(x['ticker']+' · '+x['lamp'])
    if x['light'].get('selection_reason'):
        st.caption('Für die Vollanalyse ausgewählt über '+x['light']['selection_reason']+' · Grundlage ist der Vorscan.')
    st.write(x['note'])
    if not s:return
    if f.get('name') and f['name']!=x['ticker']:st.caption(str(f['name']))
    st.write(n+' · '+x['why'])
    if not x['failed']:phase_ui.detail(st,x['light'].get('phase_one'))
    e=x['evidence']
    if e.get('level') is not None:
        st.write(f"Auf Tagesschluss über {fmt(e['level'])} achten. Vorheriger Schluss unter {fmt(e['floor'])} verwirft den Hinweis. Widerstand {fmt(e.get('target'))}.")
    for signal in e.get('signals',[]):
        st.caption(signal['kind']+' · '+signal['why'])
    current,entry=ratios(f)
    if f:
        st.write('CRV jetzt '+fmt(current)+' · CRV am oberen Entry-Rand '+fmt(entry)+
                 ' · Modell-CRV '+fmt(x['model']))
        st.caption('Entry-Zone '+str(f.get('entry_zone') or 'offen')+' · Zielbasis '+
                   str((f.get('target_provenance') or {}).get('label','offen')))
        if f.get('gates'):st.warning(' · '.join(f['gates']))
        if (f.get('chart_audit') or {}).get('phase') in ('invalid','missed','unsuitable','blocked'):
            st.caption('Chartprüfung · '+str(f['chart_audit'].get('reason') or x['note']))
        if (f.get('chart_audit') or {}).get('phase')=='ready':
            st.caption('Separater Trade-Wächter · '+str(f['chart_audit'].get('rr_reason') or 'Prüfung offen'))
        if x['light'] and x['light'].get('signal_day')==s['day']:
            other=x['light'].get('trading',{})
            if other:st.caption('Vorscan zum Vergleich · '+' · '.join(k+' '+ts.label(other,k) for k in ts.W))
    else:
        st.caption('Nur Tagesdaten aus Radar-Light. Modell-CRV ab Prüfmarke bis zum nächsten belegten Widerstand. Keine vollständige Prüfung der Einstiegssperren.')
    ts.explain(st,s)


def dashboard(st,payload,rows,now,fresh,limit,known):
    if payload.get('light_profile')==mix.COMBINED:
        counts=Counter(x['selection_reason'] for x in payload['preselection'] if x.get('selection_reason'))
        st.caption('Ausgewählt · '+' · '.join(f'{v} {k}' for k,v in counts.items()))
        if counts.get(mix.LEGACY):
            st.warning('Keine prüfbaren Trading-Scores im Vorscan. Die Auswahl erfolgte nach klassischem Light-Score.')
    mode=st.radio('Bestenlisten',LISTS,horizontal=True,key='eb_mode',label_visibility='collapsed')
    ranked=rank(payload,rows,now,fresh,mode)
    a,b,c=st.columns([1,1,1.3])
    source=a.selectbox('Analyse',['Alle Stufen','Vollanalyse','Nur Radar-Light'],key='eb_source')
    excluded=b.checkbox('Nur neue Werte',key='eb_new')
    search=c.text_input('Aktie suchen',placeholder='Ticker oder Name',key='eb_search').strip().upper()
    ranked=[x for x in ranked if (not excluded or x['ticker'] not in known)
            and (source=='Alle Stufen' or bool(x['full'])==(source=='Vollanalyse'))
            and search in (x['ticker']+' '+str(x['full'].get('name',''))).upper()]
    if not ranked:
        st.info('Keine passenden Werte. Für Veränderungen braucht es zwei erfasste Handelstage.' if mode==LISTS[3] else 'Keine passenden Werte für diese Ansicht.')
        return []
    active=[x for x in ranked if x['score'] and not x['lamp'].startswith(('🔴','⚫'))]
    low=sum(x['rr'] is not None and x['rr']<MIN_ENTRY_RR for x in active)
    missing=sum(x['rr'] is None for x in active)
    st.caption(f"{len(ranked)} Werte · {len(active)} ohne erkannte Sperre mit Score · davon {low} unter 1,5R und {missing} mit offenem CRV. Kein CRV-Ausschluss.")
    st.caption('Ampel und CRV gelten für den Fokus. Zahl neben dem Score = Veränderung in Punkten. * Teilbewertung. Gesperrte Werte stehen hinten.')
    if mode==LISTS[4]:st.caption('Drehimpuls ab 70, Trendstruktur höchstens 40 und positives kurzfristiges Momentum.')
    if mode==LISTS[3]:st.caption('Größter positiver Punktezuwachs je Aktie zum letzten früheren Scan-Tag. Die Vergleichstage können abweichen.')
    key=sha256(repr((payload['scan_id'],mode,[x['ticker'] for x in ranked])).encode()).hexdigest()[:16]
    event=st.dataframe(pd.DataFrame([table_row(x) for x in ranked]),hide_index=True,
        height=min(limit,len(ranked))*35+40,key='eb_table_'+key,on_select='rerun',selection_mode='single-row',
        column_config={'Aktie':st.column_config.TextColumn(width=76,pinned=True),
                       'Chance':st.column_config.TextColumn(width=147),
                       'Warum':st.column_config.TextColumn(width=240),
                       'Kurzfrist':st.column_config.TextColumn(width=117),
                       'Swing':st.column_config.TextColumn(width=117),
                       'CRV':st.column_config.TextColumn(width=120),
                       'Entry Δ %':st.column_config.NumberColumn(help='Negativ unter der Zone, positiv darüber. Nur Vollanalyse.')})
    selected=event.selection.rows
    item=ranked[selected[0]] if selected and selected[0]<len(ranked) else ranked[0]
    st.caption('Zeile auswählen für Details. Grün und Violett bedeuten zuerst prüfen. Gelb und Blau sind Beobachtungen. Orange warnt vor engem Spielraum oder Überdehnung.')
    with st.expander('Ampeln und CRV verstehen'):
        st.write('Die Farben der Punktzahlen zeigen technische Stärke. Die Chancenampel prüft zusätzlich Einstieg, Daten und Sperren. Kein Kauf- oder Verkaufssignal.')
        st.write('Unter der Entry-Zone zählt das technische CRV am oberen Rand, sonst das CRV zum Analysepreis. Nur geprüfte Werte zählen. Im Vorscan steht das Modell-CRV ab Prüfmarke bis zum Widerstand.')
        st.write('Unter 1R ist der Zielraum kleiner als das Risiko. Von 1 bis unter 1,5R bleibt der Wert beobachtbar. Ab 1,5R ist eine grüne Ampel möglich, wenn auch Setup, Score und Daten passen. Für den Trade-Wächter gelten seine eigenen festen Übernahmeregeln.')
    detail(st,item)
    return [item]+[x for x in ranked if x is not item]


def performance(st,storage,payload):
    try:
        _,book=radar_scores.op.read(storage,radar_scores.identity(payload))
    except Exception:
        st.warning('Erfolgskontrolle derzeit nicht lesbar.')
        return
    stage=st.radio('Auswertung',['Radar-Light','Vollanalyse'],horizontal=True,key='eb_stage')
    history=book.get(ts.FULL if stage=='Vollanalyse' else ts.KEY,{})
    from .radar_review import render_check
    render_check(st,history,stage)
    phase_ui.outcomes(st,book,'eh_radar',stage=='Vollanalyse')
    ts.outcomes(st,history,'eb_'+stage)
    st.markdown('#### Ergebnisse nach CRV')
    basis=st.radio('CRV-Basis',['Jetzt','Entry','Modell'],horizontal=True,key='eb_rr_basis') if stage=='Vollanalyse' else 'Modell'
    st.caption('Jetzt und Entry beziehen sich auf das technische CRV der Vollanalyse. Das Modell misst je Horizont den Abstand von der Prüfmarke zum Widerstand im Verhältnis zur Strukturgrenze.')
    st.caption('Nur neue Beobachtungen mit gespeicherter CRV-Basis. Feste Folgerendite ab Schlusskurs, ohne simulierte Einstiege, Stopps oder Zielverkäufe. Kein Nachweis einer optimalen Schwelle.')
    n=st.selectbox('Handelstage nach Beobachtung',radar_scores.op.DAYS,index=2,key='eb_days')
    cost=st.number_input('Kosten in Basispunkten',min_value=0,value=10,key='eb_cost')
    report=crv_report(history,n,cost,basis)
    if report:st.dataframe(pd.DataFrame(report).round(2),hide_index=True)
    else:st.info('Noch keine Beobachtungen aus der neuen Version.')


def crv_report(history,n,cost,basis='Modell'):
    rows=[]
    for name in (ts.W if basis=='Modell' else [basis]):
        groups={}
        for e in history.values():
            key='model_rr' if basis=='Modell' else 'technical_rr'
            if key not in e:continue
            val=radar.number(e[key].get(name))
            group='Offen' if val is None else 'Unter 1R' if val<1 else '1 bis unter 1,5R' if val<MIN_ENTRY_RR else 'Ab 1,5R'
            groups.setdefault(group,[]).append(e)
        for group,events in groups.items():
            net=[e['results'][str(n)]-cost/100 for e in events if str(n) in e['results']]
            rows.append({'Basis':name,'CRV':group,'Erfasst':len(events),'Auswertbar':len(net),
                         'Median netto %':median(net) if net else None,
                         'Positiv %':100*sum(v>0 for v in net)/len(net) if net else None})
    return rows
