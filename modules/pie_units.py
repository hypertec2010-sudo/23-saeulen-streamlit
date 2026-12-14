"""Explicit native-unit confirmation for existing scan snapshots, no requests."""
from copy import deepcopy
import pandas as pd
from modules import pie_valuation as pv

UNITS=['','USD','EUR','GBP','GBp','GBX','CHF','CAD','AUD','JPY','HKD','SEK','NOK','DKK','KRW','TWD','SGD','NZD','PLN','INR','BRL','MXN','CNY']


def candidates(holdings,frame,confirmed=None):
    selected={r['Ticker'] for r in holdings if r[pv.QUANTITY]>0}
    rows=[];seen=set()
    for r in frame.to_dict('records'):
        ticker=str(r.get('Ticker') or '').strip().upper()
        if ticker not in selected:continue
        if ticker in seen:continue
        seen.add(ticker);q=r.get('__pie_quote');p=r.get('__chart_patterns')
        missing=not isinstance(q,dict) or (q.get('policy')==pv.POLICY and not q.get('available') and 'Native Kurswährung/Kurseinheit' in str(q.get('reason') or ''))
        if not missing or not isinstance(p,dict) or not p.get('available') or not p.get('chart'):continue
        raw=(confirmed or {}).get(ticker,'')
        display=str(p.get('currency') or '').strip()
        # These are displayed suggestions awaiting explicit confirmation.
        # A GBP display never proves pounds versus pence, so stays blank.
        if not raw and display in UNITS and display not in {'GBP','GBp','GBX'}:raw=display
        rows.append(dict(Ticker=ticker,Kurseinheit=raw,Tagesbasis=p.get('basis_date','')))
    return pd.DataFrame(rows,columns=['Ticker','Kurseinheit','Tagesbasis'])


def validate(table):
    result={}
    for r in table.to_dict('records'):
        ticker=str(r['Ticker']).strip().upper();raw=r['Kurseinheit']
        if raw not in UNITS or not raw:raise ValueError(ticker+': tatsächliche Kurseinheit auswählen.')
        if ticker in result:raise ValueError('Ticker in Bestätigung doppelt.')
        pv.unit(raw);result[ticker]=raw
    return result


def apply(frame,confirmed):
    out=frame.copy(deep=True)
    if not confirmed or frame.empty:return out
    rows=out.to_dict('records')
    for r in rows:
        ticker=str(r.get('Ticker') or '').strip().upper();raw=confirmed.get(ticker)
        q=r.get('__pie_quote');p=r.get('__chart_patterns')
        missing=not isinstance(q,dict) or (q.get('policy')==pv.POLICY and not q.get('available') and 'Native Kurswährung/Kurseinheit' in str(q.get('reason') or ''))
        if not raw or not missing or not isinstance(p,dict):continue
        rebuilt=pv.build_quote({'ticker':ticker,'info':{'currency':raw},
                              'history_metadata':{'fetched_at':r.get('Kursdaten-Abruf')}},p)
        if rebuilt.get('available'):
            rebuilt['unit_source']='Vom Nutzer bestätigte Kurseinheit · kein Providerbeleg'
            r['__pie_quote']=rebuilt
    return pd.DataFrame(rows,index=out.index)


def render(st,holdings,frame,state,config,*,key):
    confirmed=config.get('quote_units') or {}
    table=candidates(holdings,frame,confirmed)
    if not table.empty:
        with st.expander('Fehlende native Kurseinheiten bestätigen · vorhandene Scandaten',expanded=any(t not in confirmed for t in table['Ticker'])):
            st.caption('Die Tageskurse sind vorhanden, die native Währung fehlt. Vorschläge aus der bisherigen Währungsanzeige sind NICHT verifiziert. Tatsächliche Kurseinheiten beim Broker/Chartanbieter prüfen; GBP = Pfund, GBp/GBX = Pence. Für London bleibt der Vorschlag deshalb leer. Keine zusätzlichen Yahoo-Abfragen.')
            edited=st.data_editor(table,hide_index=True,use_container_width=True,disabled=['Ticker','Tagesbasis'],
                key=key+'_unit_confirm_'+str(state.get('revision',0)),column_config={'Kurseinheit':st.column_config.SelectboxColumn('Tatsächliche native Kurseinheit',options=UNITS,required=True)})
            checked=st.checkbox('Ich habe die angezeigten Kurseinheiten geprüft; sie passen zu den gespeicherten Aktienkursen.',value=False,key=key+'_units_checked_'+str(state.get('revision',0)))
            if st.button('Geprüfte Kurseinheiten übernehmen',key=key+'_units_apply',disabled=not checked):
                try:
                    units=validate(edited)
                    state['config']=dict(config,quote_units={**confirmed,**units})
                    state['revision']=state.get('revision',0)+1
                    st.session_state[key]=state
                    st.rerun()
                except ValueError as exc:st.error(str(exc))
            st.caption('Übernahme ergänzt nur den geöffneten Pie. Anschließend Bestand und Regeln speichern. Kursalter, Schlussdatum und FX-Prüfung bleiben aktiv; fehlende Aktien werden nicht ersetzt.')
    return apply(frame,confirmed)
