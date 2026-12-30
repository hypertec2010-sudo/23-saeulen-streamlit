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
    from . import trading_scores as ts
    return dict(from_hits(bars,hits),trading=ts.calculate(row,bars,hits,book.get(ts.KEY)))


def from_hits(bars,hits):
    result={'day':bars[-1]['date'],'plans':{},'priorities':{}}
    for horizon,field in weights.FIELDS.items():
        w=weights.assess({'signals':hits},field)
        result['priorities'][horizon]=w
        if not w['count']:continue
        reps=weights.representatives({'signals':hits},field)
        entry,stop,target=weights.levels(reps)
        if not 0<stop<bars[-1]['close']<=entry:continue
        result['plans'][horizon]=dict(entry=entry,stop=stop,target=target,
                                       lamp=op.LIGHT[max(h[field] for h in hits)],
                                       signals=[h['kind'] for h in reps])
    return result


def candidates(frame,errors,book,now,*,missing=None):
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
        # Visibility for modelling is separate from rating and entry approval.
        if lamp not in ('🟢','🟡') and not comparison['plans']:
            continue
        if comparison['plans'] and not risk.risk_basis_from_row(row):
            if missing is not None:missing.append(t)
            if lamp not in ('🟢','🟡'):continue
        hints=[]
        for horizon,plan in comparison['plans'].items():
            hints.append(horizon+' '+plan['lamp'])
        label=' · '.join([t,*hints,'Hauptampel '+lamp])
        pool.append((label,row,comparison))
    # Keep scan order within each section.
    return sorted(pool,key=lambda item:not item[2]['plans'])


def filter_pool(pool,choice):
    if choice=='Alle':return pool
    if choice.endswith('-Score'):
        name=choice.split('-')[0]
        def sort_value(item):
            value=item[2].get('trading',{}).get(name)
            return value is None,-(value or 0)
        return sorted(pool,key=sort_value)
    if choice=='Mit Hinweis':return [item for item in pool if item[2]['plans']]
    if choice=='Ab Erhöht':
        return [item for item in pool if any(w['tier']>=3 for w in item[2]['priorities'].values())]
    return [item for item in pool if choice in item[2]['plans']]


def select_pool(st,pool):
    count=sum(bool(c['plans']) for _,_,c in pool)
    st.caption(f'{count} von {len(pool)} Aktien mit experimentellem Hinweis. Diese stehen oben. Die Farben neben Kurzfrist und Swing zeigen jeweils den stärksten Hinweis, die Priorität steht im Vergleich.')
    choice=st.radio('Auswahl im Risiko-Rechner',['Alle','Mit Hinweis','Kurzfrist','Swing','Ab Erhöht','Kurzfrist-Score','Swing-Score'],
                    horizontal=True,key='risk_dw_filter')
    return filter_pool(pool,choice)


def load_candidates(st,storage,scope,frame,errors):
    try:
        _,book=op.read(storage,scope)
        from .shared_live_score import attach
        book=attach(st,storage,scope,book,frame.to_dict('records'))
    except Exception:
        book=dict(events={},scores={})
        st.warning('Vergleichsspeicher nicht lesbar. Die Signalbeschleunigung fehlt.')
    from . import trading_scores as ts
    ts.outcomes(st,book.get(ts.KEY),'ea_risk')
    missing=[]
    pool=candidates(frame,errors,book,pd.Timestamp.now(tz='UTC'),missing=missing)
    if missing:
        st.info('Hinweis vorhanden, aber die Risikobasis fehlt bei '+', '.join(missing)+'. Bei Bedarf nur diese Werte im Screener neu scannen.')
    return pool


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
