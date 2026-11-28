"""Explicit selective refresh of failed/unrequested scan rows; no provider calls."""
from hashlib import sha256
import pandas as pd
from modules.live_scan_batches import normalize_tickers,selected_tickers_from_editor


def candidates(errors,allowed):
    if not isinstance(errors,pd.DataFrame) or errors.empty or 'Ticker' not in errors:return pd.DataFrame()
    allowed_set=set(normalize_tickers(allowed)[0]);rows=[];seen=set()
    for row in errors.to_dict('records'):
        ticker=str(row.get('Ticker') or '').strip().upper()
        if not ticker or ticker not in allowed_set or ticker in seen:continue
        seen.add(ticker)
        rows.append({'🔄':False,'Ticker':ticker,'Status':str(row.get('Status') or ''),'Fehler':str(row.get('Fehler') or '')})
    return pd.DataFrame(rows)


def requested_from_errors(errors,allowed,checked):
    frame=candidates(errors,allowed)
    eligible=set(frame.Ticker) if not frame.empty else set()
    return [ticker for ticker in normalize_tickers(checked)[0] if ticker in eligible]


def pause_auto_after_limit(cache):
    from modules.provider_trace import has_limit
    errors=(cache or {}).get('live_errors')
    frame=errors if isinstance(errors,pd.DataFrame) else pd.DataFrame(errors or [])
    return has_limit(frame)


def render(st,errors,*,allowed,identity,quarantined=False,cache_ready=True):
    frame=candidates(errors,allowed)
    if frame.empty:return
    prefix='failed_refresh_cv_'+sha256(str(identity).encode()).hexdigest()[:16]
    selected=st.session_state.get(prefix+'_selected',[])
    selected=requested_from_errors(errors,allowed,selected)
    nonce=int(st.session_state.get(prefix+'_nonce',0))
    st.markdown('**Fehlende Werte gezielt nachladen**')
    st.caption('Hier sind auch Werte ohne Ergebniszeile auswählbar. Auswahl allein startet keine Abfrage. Zuerst können die bewusst nicht angefragten Werte markiert werden; der auslösende Fehler wird dabei nicht mit ausgewählt.')
    if st.button('Nicht angefragte Werte markieren',key=prefix+'_unrequested'):
        selected=frame.loc[frame.Status.str.startswith('Nicht angefragt'),'Ticker'].tolist()
        st.session_state[prefix+'_selected']=selected
        st.session_state[prefix+'_nonce']=nonce+1
        st.rerun()
    frame['🔄']=frame.Ticker.isin(selected)
    content=sha256(frame[['Ticker','Status','Fehler']].to_json().encode()).hexdigest()[:10]
    edited=st.data_editor(frame,hide_index=True,use_container_width=True,
        disabled=['Ticker','Status','Fehler'],
        column_config={'🔄':st.column_config.CheckboxColumn('🔄',default=False)},
        key=prefix+'_editor_'+str(nonce)+'_'+content)
    selected=requested_from_errors(errors,allowed,selected_tickers_from_editor(edited))
    st.session_state[prefix+'_selected']=selected
    if quarantined:st.info('Yahoo-Cooldown aktiv. Auswahl möglich; Abfragen bleiben bis zum Ablauf gesperrt.')
    if not cache_ready:st.warning('Kein kompatibler Scan-Grundstand vorhanden; gezieltes Nachladen ist noch nicht verfügbar.')
    if st.button(f'Nur diese fehlenden Werte prüfen ({len(selected)})',key=prefix+'_run',
        disabled=not selected or quarantined or not cache_ready):
        st.session_state['v3021e_pending_selective_scan']=list(selected)
        st.rerun()
