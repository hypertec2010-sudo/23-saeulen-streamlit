"""Experimental, long-only observation of closed daily bars. No data fetching."""
from hashlib import sha256
from statistics import mean, median
from functools import lru_cache
from math import isfinite
import pandas as pd
from modules.chart_markets import market_for, daily_frame, completed_day, calendar
from modules.market_calendar import bounds
from modules.chart_patterns import POLICY
from . import opportunity_rules_ds as ds

KEY='__opportunity_dq'
DAYS=(1,3,5,10,20)
NAMES=('Signalbeschleunigung','Bärenfalle','Relative Stärke','Ausbruchsvorbereitung','Erster Rücksetzer') + ds.EXTRA
LIGHT=['⚪','🟡','🟢']


def num(x):
    try:
        n=float(x)
        return n if isfinite(n) else None
    except (ValueError,TypeError):
        return None


def benchmark(frame):
    try:
        if not isinstance(frame,pd.DataFrame) or not isinstance(frame.index,pd.DatetimeIndex):
            return {}
        series=frame.Close.tail(48)
        dates=[d.date().isoformat() for d in series.index]
        if dates!=sorted(set(dates)):return {}
        return dict(zip(dates,map(num,series)))
    except (AttributeError,TypeError,ValueError):
        return {}


def evidence(result, package):
    """Keep only volume and aligned benchmark context missing from the chart."""
    try:
        day=package['basis_date']
        frame=daily_frame(result['df'],package['market'])
        frame=frame.loc[frame.index.date<=pd.Timestamp(day).date()].tail(35)
        stamp=(result.get('history_metadata') or {}).get('fetched_at')
        from .pie_groups import sector
        return dict(date=day,sector=sector(result), volumes=benchmark(frame[['Volume']].rename(columns={'Volume':'Close'}))
                    if 'Volume' in frame else {}, index=result.get('benchmark_symbol') or '',
                    etf=result.get('sector_etf_symbol') or '', etf_closes=result.get('_sector_ei') or {},
                    bench=result.get('_benchmark_dq') or {}, fetched=str(stamp or ''))
    except (KeyError,AttributeError,ValueError,TypeError):
        return {}


def validated(row,now):
    p=row.get('__chart_patterns')
    t=row['Ticker']
    if not isinstance(p,dict) or p.get('policy')!=POLICY or not p.get('available') or p.get('ticker')!=t:
        raise ValueError('Kein vollständiger Chartbeleg')
    market=market_for(t)
    day=completed_day(now,market)
    if p.get('stale') or p.get('basis_date')!=day.isoformat():
        raise ValueError('Tagesdaten veraltet · '+str(p.get('basis_date','–')))
    extra=row.get(KEY)
    if (not isinstance(extra,dict) or extra.get('date')!=day.isoformat()
            or not all(isinstance(extra.get(k),dict) for k in ('volumes','bench'))):
        raise ValueError('Erst nach neuer Analyse verfügbar')
    if extra.get('fetched'):
        stamp=pd.Timestamp(extra['fetched'])
        hours=bounds(day,market)
        if stamp.tzinfo is None or not hours or not hours[1]+pd.Timedelta(minutes=30)<=stamp<=now:
            raise ValueError('Abrufzeit außerhalb der gültigen Tagesbasis')
    else:
        raise ValueError('Abrufzeit fehlt')
    bars=p['chart']
    dates=[b['date'] for b in bars]
    if len(bars)<60 or dates!=sorted(set(dates)) or dates[-1]!=day.isoformat():
        raise ValueError('Tagesreihe unvollständig')
    for b in bars:
        o,h,l,c=[float(b[k]) for k in ('open','high','low','close')]
        if not 0<l<=min(o,c)<=max(o,c)<=h or not all(map(isfinite,(o,h,l,c))):
            raise ValueError('Ungültige Kerze')
    return bars,extra


def detect(bars,extra,previous,score):
    o,h,l,c=[[float(b[k]) for b in bars] for k in ('open','high','low','close')]
    dates=[b['date'] for b in bars]
    v=[num(extra['volumes'].get(d)) for d in dates]
    tr=[max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1])) for i in range(1,len(c))]
    atr=mean(tr[-14:])
    if atr<=0:raise ValueError('Keine messbare Handelsspanne')
    signals=[]
    notes=[]
    price=c[-1]
    def add(i,level,floor,why,short,swing):
        if not 0<floor<price<=level:return
        gap=level-price
        short=short if gap<=min(atr,price*.02) else 0
        swing=swing if gap<=min(2*atr,price*.05) else 0
        if not short and not swing:
            notes.append(NAMES[i]+' zu weit entfernt')
            return
        ceilings=[h[j] for j in range(len(h)-60,len(h)-3)
                  if h[j]>level and h[j]==max(h[j-2:j+3])]
        target=min(ceilings,default=None)
        signals.append(dict(kind=NAMES[i],level=level,floor=floor,short=short,swing=swing,
            why=why,dist=100*gap/price,target=target,
            crv=(target-level)/(level-floor) if target else None))
    # Score change must coincide with an improving price impulse.
    ret5=100*(price/c[-6]-1)
    if previous is None or score is None:
        notes.append('Vergleichsscan fehlt')
    elif score-previous>=6 and price>c[-2] and ret5>100*(c[-6]/c[-11]-1):
        add(0,max(h[-3:]),min(l[-3:]),f'Live-Score {previous:g} → {score:g}, 5-Tage-Dynamik verbessert',2,1)
    volume=all(x is not None and x>0 for x in v[-31:])
    if not volume:notes.append('Volumenreihe unvollständig')
    support=min(l[-21:-1])
    if l[-1]<support<price and price>o[-1] and price>=l[-1]+.65*(h[-1]-l[-1]):
        strong=volume and v[-1]>=1.3*mean(v[-21:-1])
        add(1,h[-1],l[-1],f'20-Tage-Tief {support:.2f} zurückerobert'+
            (', deutlich erhöhtes Volumen' if strong else ', ohne Volumenbestätigung'),2 if strong else 1,1)
    idx=extra['bench']
    ref=[num(idx.get(d)) for d in dates[-16:]]
    if not extra['index'] or not all(x and x>0 for x in ref) or sorted(d for d in idx if dates[-16]<=d<=dates[-1])!=dates[-16:]:
        notes.append('Kein vergleichbarer Indexstand')
    else:
        pairs=[(100*(ref[j]/ref[j-1]-1),100*(c[j-16]/c[j-17]-1)) for j in range(1,16)]
        down=[s-m for m,s in pairs if m<=-.5]
        up=[s-m for m,s in pairs if m>=.5]
        if len(down)>=3 and mean(down)>=.5 and ret5>0:
            rebound=len(up)>=2 and mean(up)>0
            add(2,max(h[-5:]),min(l[-5:]),f"{extra['index']} an {len(down)} schwachen Tagen im Mittel um {mean(down):.1f} Prozentpunkte übertroffen"+
                (', auch an Erholungstagen stärker' if rebound else ''),1,2 if rebound else 1)
    resistance=max(h[-21:-1])
    if (price<resistance and mean(tr[-5:])<=.75*mean(tr[-20:-5])
            and min(l[-5:])>min(l[-10:-5]) and price>mean(c[-20:])):
        dry=volume and mean(v[-5:])<.85*mean(v[-20:-5])
        add(3,resistance,min(l[-5:]),'Engere Spanne und höhere Tiefs'+
            (', Volumen sinkt' if dry else ', Volumenrückgang offen'),2 if dry else 1,2 if dry else 1)
    if volume:
        for i in range(len(c)-3,len(c)-10,-1):
            line=max(h[i-20:i])
            if c[i]<=line or c[i]-c[i-1]<atr or v[i]<1.4*mean(v[i-20:i]):continue
            moves=[c[j]-c[j-1] for j in range(i+1,len(c)-1)]
            if (min(moves)<0 and all(x<=0 for x in moves[next(j for j,x in enumerate(moves) if x<0):])
                    and price>max(o[-1],c[-2]) and min(c[i+1:])>=line
                    and min(l[i+1:])<=line+atr and mean(v[i+1:-1])<.8*v[i]):
                add(4,h[-1],min(l[i+1:]),f'Ausbruch am {dates[i]}, erster ruhiger Rücklauf an {line:.2f} hält',1,2)
            break
    ds.extra_rules(o,h,l,c,v,dates,tr,add)
    ds.combine(signals,NAMES,add)
    return signals,notes


def inspect_row(row,book,now):
    bars,extra=validated(row,now)
    ticker=row['Ticker']
    score=num(str(row.get('Radar-Light-Score',row.get('Sofort-Score',row.get('Live-Score','')))).split('/')[0])
    if score is not None and not 0<=score<=100:score=None
    dates=[b['date'] for b in bars]
    past=book['scores'].get(ticker,{})
    previous=next((past[d] for d in reversed(dates[-6:-1]) if d in past),None)
    signals,notes=detect(bars,extra,previous,score)
    for label in ('Radar-Light-Score','Sofort-Score'):
        if label in row:
            for hit in signals:
                hit['why']=hit['why'].replace('Live-Score',label)
            break
    return bars,score,signals,notes


@lru_cache(maxsize=8192)
def _session_gap(day,date,market):
    # All tickers at one exchange share the same daily boundaries.
    return date<=day or (date-day).days>31 or any(bounds(x.date(),market) for x in pd.date_range(day,date,inclusive='neither'))


def follow(event,bars,market,*,price_only=False):
    """Measure close-to-close observations. A touch alone never confirms."""
    if '20' in event['results']:return
    start=next((i for i,b in enumerate(bars) if b['date']==event['day']),None)
    if start is None or abs(bars[start]['close']/event['close']-1)>1e-6:
        event['error']='Kursbasis geändert oder nicht mehr verfügbar'
        return
    future=bars[start+1:start+21]
    if not future:return
    day=pd.Timestamp(event['day']).date()
    status='Offen'
    entry=None
    results={}
    for n,b in enumerate(future,1):
        date=pd.Timestamp(b['date']).date()
        if _session_gap(day,date,market):
            event['error']='Lücke in den Folgedaten'
            return
        hours=bounds(date,market)
        if not hours or hours[1]<=pd.Timestamp(event['seen']):
            event['error']='Folgeschluss nicht nach Erfassung'
            return
        day=date
        if price_only:
            if n in DAYS:
                results[str(n)]=100*(b['close']/event['close']-1)
            continue
        if status=='Bestätigt' and entry is None:
            entry=num(b.get('open'))
        if status=='Offen':
            if b['close']<event['floor']:status='Vorher verworfen'
            elif b['close']>event['level']:status='Bestätigt'
        if n in DAYS:
            results[str(n)]=dict(status=status,entry=entry,after=100*(b['close']/entry-1) if entry else None,change=100*(b['close']/event['close']-1),
                                adverse=100*(min(x['low'] for x in future[:n])/event['close']-1))
    event.pop('error',None)
    event['results'].update(results)


def record(book,rows,now):
    from . import live_priorities as live
    from . import trading_scores as ts
    scored=book.get(ts.KEY,{})
    waiting=live.pending(scored)
    history=book.get(live.KEY)
    prior=live.pending(history) if history is not None else {}
    by_ticker={}
    for event in book['events'].values():
        if '20' not in event['results']:
            by_ticker.setdefault(event['ticker'],[]).append(event)
    for row in rows:
        try:
            t=row['Ticker']
            bars,score,hits,_=inspect_row(row,book,now)
            day=bars[-1]['date']
            ts.observe(scored,waiting,row,bars,ts.calculate(row,bars,hits),now)
            if history is not None:
                live.observe(history,prior,row,bars,score,hits,now)
            past=book['scores'].setdefault(t,{})
            if score is not None:past[day]=score
            book['scores'][t]={d:past[d] for d in sorted(past)[-8:]}
            for old in by_ticker.get(t,[]):
                if old['day']<day:
                    follow(old,bars,market_for(t))
            for hit in hits:
                k='|'.join([t,day,hit['kind']])
                book['events'].setdefault(k,dict(**hit,ticker=t,day=day,seen=now.isoformat(),
                    close=bars[-1]['close'],lamp=str(row.get('Ampel','–')),results={}))
        except (ValueError,TypeError,KeyError,IndexError,OverflowError):
            continue
    if scored:book[ts.KEY]=scored
    live.trim(scored)
    if history is not None:live.trim(history)
    events=book['events']
    if len(events)>3000:
        book['events']=dict(sorted(events.items(),key=lambda item:item[1]['seen'])[-3000:])


def read(storage,scope,refresh=False):
    key='opportunities_dq_'+sha256(repr(tuple(scope)).encode()).hexdigest()[:24]
    owner=storage.user_id
    if not owner:raise ValueError('Benutzerbereich fehlt')
    data=storage.load_result(key,force_refresh=refresh)
    if not data.ok or getattr(storage,'degraded',False):raise ValueError('Speicher nicht verfügbar')
    book=data.data if data.found else dict(owner=owner,scope=list(scope),events={},scores={})
    if (not isinstance(book,dict) or book.get('owner')!=owner or book.get('scope')!=list(scope)
        or not all(isinstance(book.get(k),dict) for k in ('events','scores'))):
        raise ValueError('Prüfstände nicht eindeutig zuordenbar')
    return key,book


def capture(st,storage,scope,frame,selected=None,errors=None):
    if not isinstance(frame,pd.DataFrame) or frame.empty:return
    try:
        key,book=read(storage,scope,True)
        from . import live_priorities as live
        book.setdefault(live.KEY,{})
        failed=failed_tickers(errors)
        rows=[r for r in frame.to_dict('records') if str(r['Ticker']).strip().upper() not in failed]
        if selected is not None:rows=[r for r in rows if r['Ticker'] in selected]
        from .shared_live_score import attach
        now=pd.Timestamp.now(tz='UTC')
        book=attach(st,storage,scope,book,rows,now,capture=True)
        record(book,rows,now)
        from . import phase_one as phase, phase_history
        items=phase.evaluate(rows,now,phase.reference(storage),str(scope[0]),single=selected is not None)
        phase_history.capture(book,rows,items,now,partial=selected is not None)
        if not storage.save_namespace(key,book) or storage.degraded:raise ValueError('Speichern fehlgeschlagen')
        if selected is None:
            try:phase.share(storage,items,str(scope[0]))
            except Exception:st.warning('Listenvergleich für die Sofortanalyse nicht gespeichert.')
    except Exception:
        st.warning('Chancenprotokoll konnte nicht sicher gespeichert werden. Scan bleibt verfügbar.')


def report(book,n,cost):
    detail=[]
    for e in sorted(book['events'].values(),key=lambda e:e['seen'],reverse=True):
        result=e['results'].get(str(n))
        detail.append({'Ticker':e['ticker'],'Basis':e['day'],'Setup':e['kind'],'Hauptampel':e['lamp'],
            'Kombination':' + '.join(e.get('components',[])),
            'Prüfmarke':e['level'],'Strukturgrenze':e['floor'],
            'Status':result['status'] if result else e.get('error','Noch keine Folgedaten'),
            'Eröffnung nach Bestätigung':result.get('entry') if result else None,
            'Ab Eröffnung netto %':result['after']-cost/100 if result and result.get('after') is not None else None,
            'Kursänderung %':result['change'] if result else None,
            'Nach Modellkosten %':result['change']-cost/100 if result else None,
            'Tief ggü. Basis %':result['adverse'] if result else None})
    return summarize(detail,'Setup',NAMES),detail


def summarize(detail,field,labels):
    grouped=[]
    for name in labels:
        subset=[r for r in detail if r[field]==name]
        if not subset:continue
        ready=[r for r in subset if r['Kursänderung %'] is not None]
        net=[r['Nach Modellkosten %'] for r in ready]
        after=[r['Ab Eröffnung netto %'] for r in ready if r['Ab Eröffnung netto %'] is not None]
        grouped.append({field:name,'Erfasst':len(subset),'Auswertbar':len(net),
            'Bestätigt':sum(r['Status']=='Bestätigt' for r in ready),
            'Ohne Bestätigung':sum(r['Status']!='Bestätigt' for r in ready),
            'Ab Eröffnung messbar':len(after),'Ab Eröffnung negativ':sum(x<0 for x in after),
            'Median ab Eröffnung %':median(after) if after else None,
            'Ab Hinweis positiv %':100*sum(x>0 for x in net)/len(net) if net else None,
            'Median ab Hinweis %':median(net) if net else None})
    return grouped


def highlight_combinations(st, rows):
    combined=[r for r in rows if r['Setup']==ds.EXTRA[-1] and r.get('Stand','aktuell')=='aktuell']
    if combined:
        st.markdown(f"**Mehrere Signalarten bei {len(combined)} Aktien**")
        for r in combined[:3]:
            st.write(r['Ticker']+' · '+r['Grund'])


def failed_tickers(errors):
    return set(errors['Ticker'].astype(str).str.strip().str.upper()) if isinstance(errors,pd.DataFrame) and 'Ticker' in errors else set()


def render(st,storage,scope,frame,errors=None):
    from . import live_priorities as live
    failed=failed_tickers(errors)
    ratings={}
    now=pd.Timestamp.now(tz='UTC')
    try:
        _,book=read(storage,scope)
        from .shared_live_score import attach
        book=attach(st,storage,scope,book,frame.to_dict('records'))
    except Exception:
        book=dict(events={},scores={})
        st.warning('Chancenprotokoll nicht lesbar. Scanvergleich und Verlauf fehlen.')
    entries=[]
    checks=[{'Ticker':t,'Tagesbasis':'–','Befund':'Letzte Aktualisierung fehlgeschlagen'} for t in sorted(failed)]
    for row in frame.to_dict('records'):
        t=row.get('Ticker','–')
        if str(t).strip().upper() in failed:continue
        try:
            bars,score,hits,notes=inspect_row(row,book,now)
            from . import trading_scores as ts
            rating=live.assess(t,score,hits)
            rating['trading']=ts.calculate(row,bars,hits,book.get(ts.KEY))
            ratings[str(t).strip().upper()]=rating
            groups={horizon+' · Gruppen':', '.join(rating['weights'][field]['groups']) or 'Keine'
                    for horizon,field in live.weights.FIELDS.items()}
            checks.append({'Ticker':t,'Tagesbasis':bars[-1]['date'],'Live-Score':score,**groups,'Befund':' · '.join(notes) or
                ('Keine offenen Prüfpunkte' if hits else 'Kein nahes Setup')})
            for hit in hits:
                entries.append({'Ticker':t,'Setup':hit['kind'],'Kurzfrist':LIGHT[hit['short']],
                    'Swing':LIGHT[hit['swing']],'Abstand %':hit['dist'],'Prüfmarke':hit['level'],
                    'Schluss':bars[-1]['close'],'Einheit':row['__chart_patterns'].get('currency') or 'offen',
                    'Strukturgrenze':hit['floor'],'Widerstand':hit['target'],'CRV bis Widerstand':hit['crv'],
                    'Hauptampel':str(row.get('Ampel','–')),'Tagesbasis':bars[-1]['date'],'Grund':hit['why']})
        except (ValueError,TypeError,IndexError,KeyError,OverflowError) as err:
            checks.append({'Ticker':t,'Tagesbasis':'–','Befund':str(err)[:110]})
    with st.expander(f'Kurzfrist- & Swing-Chancen · {len(entries)} Hinweise für {len(set(x["Ticker"] for x in entries))} Aktien'):
        st.caption('Experimentell · 🟢 zuerst prüfen · 🟡 beobachten · ⚪ außerhalb des Profils. Tagesbasis der gesamten Scanliste, unabhängig vom Aktivfilter. Keine Kauf- oder Paketfreigabe.')
        profile=st.radio('Zeithorizont',['Beide','Kurzfrist','Swing'],horizontal=True,key='dq_profile')
        shown=[x for x in entries if profile=='Beide' or x[profile]!=LIGHT[0]]
        def priority(r):
            return max(LIGHT.index(r[k]) for k in (['Kurzfrist','Swing'] if profile=='Beide' else [profile]))
        shown.sort(key=lambda r:(-priority(r),r['Abstand %']))
        if shown:
            highlight_combinations(st,shown)
            st.dataframe(pd.DataFrame(shown).round(4),hide_index=True)
            selected=st.selectbox('Hinweis im Detail',range(len(shown)),format_func=lambda i:shown[i]['Ticker']+' · '+shown[i]['Setup'],key='dq_item')
            r=shown[selected]
            st.write(r['Grund']+'.')
            st.write(f"Auf Tagesschluss über {r['Prüfmarke']:.4f} {r['Einheit']} achten. Ein Schluss unter {r['Strukturgrenze']:.4f} davor verwirft den Hinweis.")
            st.caption('CRV ab Prüfmarke bis zum nächsten höheren lokalen Hoch der letzten 60 Kerzen, bezogen auf die Strukturgrenze. Ohne belegtes Hoch bleibt es offen. Kosten fehlen.')
        else:st.info('Kein aktueller Hinweis im gewählten Profil. Datenprüfung unten beachten.')
        blocked=sum(x['Tagesbasis']=='–' for x in checks)
        if blocked:st.caption(f'{blocked} Aktien ohne verwendbaren aktuellen Stand. Gründe unter Datenprüfung.')
        if st.checkbox('Datenprüfung und Regeln anzeigen',key='dq_show'):
            st.dataframe(pd.DataFrame(checks),hide_index=True)
            st.caption('Kurzfrist bis 2 % und 1 ATR Abstand, Swing bis 5 % und 2 ATR. ATR misst die übliche Tagesspanne inklusive Kurslücken. Schwellen sind experimentell.')
            st.write(ds.HELP)
            st.write('Signalbeschleunigung ab 6 zusätzlichen Live-Score-Punkten gegenüber dem letzten gemeinsamen Stand aus Screener oder Sofortanalyse im gleichen Live-Profil innerhalb der vorigen fünf Tageskerzen bei besserer Kursdynamik. Bärenfalle bei Rückeroberung des vorherigen 20-Tage-Tiefs mit starkem Schluss. Relative Stärke vergleicht 15 Tagesintervalle mit dem Index. Ausbruchsvorbereitung prüft engere Spannen und höhere Tiefs am 20-Tage-Hoch. Erster Rücksetzer prüft einen Volumenimpuls, leiseren Rücklauf und frische Erholung.')
        render_outcomes(st, book, 'dq', 'Watchliste, Stil und Horizont')
        if not book.get(live.KEY):
            st.caption('Die Erfolgskontrolle nach Live-Priorität beginnt mit dem ersten neuen Scan mit prüfbaren Tagesdaten.')
    from . import trading_scores as ts
    from . import phase_one as phase, phase_ui
    items=phase.evaluate([r for r in frame.to_dict('records') if r.get('Ticker') in ratings],now,
                         phase.reference(storage),str(scope[0]))
    for t,x in items.items():ratings[t]['phase']=x
    phase_ui.headline(st,items)
    phase_ui.panel(st,items,'eh_live')
    phase_ui.outcomes(st,book,'eh_live')
    ts.outcomes(st,book.get(ts.KEY),'ea_live')
    return ratings


def render_outcomes(st, book, prefix, scope_label):
    st.markdown('**Erfolgskontrolle**')
    if prefix!='dy_archive':st.caption(f'Automatisch ab dem ersten neuen Scan je {scope_label}. Je Aktie, Setup und Tagesbasis zählt der erste Hinweis. Wiederholungen an Folgetagen können sich überschneiden. Bis zu 3.000 Hinweise.')
    if not book['events']:
        st.info('Noch keine Hinweise protokolliert.')
        if not book.get('light_weight_dt') and not book.get('live_weight_du'):
            return
    n=st.selectbox('Handelstage nach dem Hinweis',DAYS,index=2,key=prefix+'_n')
    cost=st.number_input('Modellkosten insgesamt in Basispunkten',min_value=0,value=10,key=prefix+'_cost')
    if prefix in ('dq','single_dy','dy_archive') and book.get('live_weight_du'):
        from .live_priorities import outcomes
        outcomes(st,book['live_weight_du'],n,cost,single=prefix!='dq')
    if not book['events']:return
    grouped,detail=report(book,n,cost)
    st.dataframe(pd.DataFrame(grouped).round(2),hide_index=True)
    combinations=sorted({r['Kombination'] for r in detail if r['Kombination']})
    if combinations:
        st.caption('Kombinationen nach Bestandteilen. Die gleichen Hinweise stehen oben zusammengefasst. Einzelsignale und Kombinationen können dieselbe Kursbewegung erfassen.')
        st.dataframe(pd.DataFrame(summarize(detail,'Kombination',combinations)).round(2),hide_index=True)
    st.caption('Ab Hinweis zählt der ursprüngliche Tagesschluss. Ab Eröffnung zählt die erste Eröffnung nach einem bestätigenden Schluss über der Prüfmarke. Ein früherer Schluss unter der Strukturgrenze verwirft den Hinweis. Beide Vergleiche enden am gewählten Folgetag ab Hinweis und berücksichtigen die Modellkosten. Ohne Folgeeröffnung bleibt der zweite Wert offen. Keine Stopps oder Zielverkäufe simuliert.')
    if st.checkbox('Einzelergebnisse anzeigen',key=prefix+'_details'):
        table=pd.DataFrame(detail)
        st.dataframe(table.round(4),hide_index=True)
        st.download_button('Ergebnisse als CSV',table.to_csv(index=False).encode('utf-8-sig'),file_name='CHSM_Chancen.csv',key=prefix+'_export')
