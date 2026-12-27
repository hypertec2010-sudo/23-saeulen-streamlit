"""Read-only risk scenarios from the current watchlist's existing daily evidence."""
import pandas as pd
from . import opportunities as op
from . import radar_weighting as weights
from . import risk_calculator as risk


def unit(value):
    text=str(value or '').strip()
    if text in ('GBp','GBX','GBx'):return 'GBX'
    return '' if text.lower() in ('','nan','none','-','n/a') else text.upper()


def quote_unit(row):
    basis=row.get('__risk_basis')
    chart=row.get('__chart_patterns')
    quoted=unit(basis.get('currency')) if isinstance(basis,dict) else ''
    if not quoted and isinstance(chart,dict):
        quoted=unit(chart.get('currency'))
    return quoted or risk._v2410_infer_quote_currency(row.get('Ticker'),row,result=basis,fallback='USD')


def evaluate(row,book,now):
    """Use exactly the horizon-specific representatives used by Live priorities."""
    bars,_,hits,_=op.inspect_row(row,book,now)
    result={'day':bars[-1]['date'],'plans':{},'priorities':{}}
    for horizon,field in weights.FIELDS.items():
        w=weights.assess({'signals':hits},field)
        result['priorities'][horizon]=w
        if not w['count']:continue
        reps=weights.representatives({'signals':hits},field)
        entry,stop,target=weights.levels(reps)
        if not 0<stop<bars[-1]['close']<=entry:continue
        result['plans'][horizon]=dict(entry=entry,stop=stop,target=target,
                                       signals=[h['kind'] for h in reps])
    return result


def candidates(frame,errors,book,now):
    failed=op.failed_tickers(errors)
    pool=[]
    if not isinstance(frame,pd.DataFrame) or 'Ticker' not in frame:return pool
    duplicates=frame['Ticker'].astype(str).str.strip().str.upper()
    failed.update(duplicates[duplicates.duplicated(keep=False)])
    for row in frame.to_dict('records'):
        t=str(row.get('Ticker','')).strip().upper()
        lamp=str(row.get('Ampel','')).strip()
        if not t or t in failed:continue
        try:
            comparison=evaluate(row,book,now)
        except (ValueError,TypeError,KeyError,IndexError,OverflowError):
            comparison={'plans':{},'priorities':{},'day':''}
        elevated=any(w['tier']>=3 for w in comparison['priorities'].values())
        if lamp not in ('🟢','🟡') and not (lamp in ('🔴','⚪') and elevated):
            continue
        labels=[h+' '+weights.label(w) for h,w in comparison['priorities'].items()]
        label=' · '.join([lamp+' '+t, str(row.get('Status') or '–'),
                          str(row.get('Live-Score') or '–'), 'Kurs '+str(row.get('Kurs','–'))]+labels)
        pool.append((label,row,comparison))
    return pool


def load_candidates(st,storage,scope,frame,errors):
    try:
        _,book=op.read(storage,scope)
    except Exception:
        book=dict(events={},scores={})
        st.warning('Vergleichsspeicher nicht lesbar. Die Signalbeschleunigung fehlt.')
    return candidates(frame,errors,book,pd.Timestamp.now(tz='UTC'))


def compare(basis,context,account,pct,cap):
    standard=dict(entry=basis['price'],stop=basis.get('stop'),target=basis.get('target'))
    rows=[]
    for name in ('Klassisch','Kurzfrist','Swing'):
        plan=standard if name=='Klassisch' else context['plans'].get(name)
        w=context['priorities'].get(name)
        data={'Variante':name,'Priorität':weights.label(w) if w else '–'}
        if not plan:
            data['Hinweis']='Kein nahes Signal' if w else 'Tagesdaten nicht prüfbar'
            rows.append(data)
            continue
        entry,stop,target=(plan[k] for k in ('entry','stop','target'))
        calc=risk._v230_calculate_position_size(entry,stop,target,account,pct,cap)
        data.update({'Einstieg':entry,'Stop':stop,'Ziel':target})
        if not calc['ok']:
            data['Hinweis']=calc['error']
        else:
            data.update({'Abstand %':calc['stop_distance_pct'],'CRV':calc['crv'],
                         'Stück':calc['shares'],'Positionswert':calc['position_value'],
                         'Risiko':calc['actual_risk']})
            notes=[]
            if target is None:notes.append('Ziel offen')
            elif target<=entry:notes.append('Ziel nicht über Einstieg')
            if name=='Klassisch' and not basis.get('crv_eligible'):notes.append('Näherung')
            if calc['capped']:notes.append('Positionslimit')
            if not calc['shares']:notes.append('Keine ganze Aktie')
            data['Hinweis']=' · '.join(notes) or '–'
        rows.append(data)
    return rows


def show(st,basis,context,account,pct,cap,currency):
    rows=compare(basis,context,account,pct,cap)
    st.markdown('**Direktvergleich · Klassisch, Kurzfrist und Swing**')
    st.caption(f"Gemeinsames Risikobudget · {account*pct/100:.2f} {currency} je Szenario. Die Varianten sind Alternativen. Alle Beträge einschließlich Depotgröße in {currency}. Keine Währungsumrechnung.")
    table=pd.DataFrame(rows).reindex(columns=['Variante','Priorität','Einstieg','Stop','Abstand %','Ziel','CRV','Stück','Positionswert','Risiko','Hinweis'])
    table['Stück']=table['Stück'].astype('Int64')
    st.dataframe(table.round(4),hide_index=True)
    if not context['priorities']:
        st.info('Keine aktuelle, prüfbare Tagesbasis für Kurzfrist und Swing. Die klassische Rechnung verwendet den gespeicherten Analysestand.')
        return
    st.caption('Tagesbasis '+context['day']+' · Einstieg an der höchsten Prüfmarke, Modell-Stop an der tiefsten Strukturgrenze, Ziel am nächsten belegten Widerstand darüber. Die Rechnung setzt die Prüfmarke als Einstieg an. Der tatsächliche Ausführungskurs kann abweichen. Fehlende Ziele und CRV bleiben offen.')
    for name,plan in context['plans'].items():
        st.write(name+' · '+', '.join(plan['signals']))
    if len(context['plans'])==2 and all(context['plans']['Swing'][k]==context['plans']['Kurzfrist'][k] for k in ('entry','stop','target')):
        st.caption('Beide Zeithorizonte ergeben dieselben Kursmarken und damit dieselbe Stückzahl.')
