"""Trading 212 Pie snapshot import. No transaction booking or provider calls."""
import csv
from decimal import Decimal, InvalidOperation
from io import StringIO
import math
import re
import pandas as pd
from modules.pie_valuation import QUANTITY

MAX_BYTES=2_000_000


def _text(value):
    return '' if value is None or pd.isna(value) else str(value).strip()


def parse(data):
    if not isinstance(data,bytes) or not data or len(data)>MAX_BYTES:
        raise ValueError('CSV leer oder größer als 2 MB.')
    try:
        text=data.decode('utf-8-sig')
        delimiter=csv.Sniffer().sniff(text[:8192],delimiters=',;\t').delimiter
        reader=csv.reader(StringIO(text),delimiter=delimiter,strict=True)
        headers=[v.strip() for v in next(reader)]
        if len(set(headers))!=len(headers) or not {'Slice','Name','Owned quantity'}.issubset(headers):
            raise ValueError('Erwartet wird ein Pie-Export mit Slice, Name und Owned quantity; kein Transaktionsbericht.')
        rows=[];seen=set();total=None
        for values in reader:
            if not values or all(not v.strip() for v in values):continue
            if len(values)!=len(headers):raise ValueError('CSV-Zeile hat eine abweichende Spaltenzahl.')
            r=dict(zip(headers,values));symbol=r['Slice'].strip().upper()
            if symbol=='TOTAL':
                if total is not None:raise ValueError('Mehrere Total-Zeilen im Export.')
                total=dict(name=r['Name'].strip(),value=r.get('Value','').strip())
                continue
            if not re.fullmatch(r'[A-Z0-9][A-Z0-9.\-]{0,23}',symbol) or symbol in seen:
                raise ValueError('CSV-Symbol fehlt, ist ungültig oder doppelt: '+symbol)
            raw=r['Owned quantity'].strip()
            if not re.fullmatch(r'\d+(?:[.,]\d+)?',raw):
                raise ValueError(symbol+': Owned quantity ist keine nichtnegative Stückzahl.')
            quantity=Decimal(raw.replace(',','.'));numeric=float(quantity)
            if not math.isfinite(numeric) or (quantity>0 and numeric==0):
                raise ValueError(symbol+': Stückzahl außerhalb des unterstützten Zahlenbereichs.')
            if not r['Name'].strip():raise ValueError(symbol+': Aktienname fehlt.')
            rows.append(dict(source=symbol,name=r['Name'].strip(),quantity=numeric,quantity_text=str(quantity)))
            seen.add(symbol)
            if len(rows)>500:raise ValueError('Maximal 500 Pie-Zeilen pro Import.')
        if not rows:raise ValueError('Keine Aktien mit Stückzahlen im Export.')
        return dict(rows=rows,total=total)
    except (UnicodeError,csv.Error,StopIteration,InvalidOperation) as exc:
        raise ValueError('CSV nicht als gültiger UTF-8-Pie-Export lesbar.') from exc


def mapping_table(package,frame,config):
    scan={str(r.get('Ticker') or '').strip().upper():r for r in frame.to_dict('records')}
    prior={str(r['Ticker']).strip().upper():r for r in config.get('holdings',[])}
    known=config.get('pie_csv_mapping') or {};result=[]
    for r in package['rows']:
        # Never guess a suffix, ADR, share class, name match or alternate listing.
        target=str(known.get(r['source']) or (r['source'] if r['source'] in scan or r['source'] in prior else '')).strip().upper()
        group=str(prior.get(target,{}).get('Gruppe') or scan.get(target,{}).get('__env_sector') or '').strip()
        if group.casefold() in {'nan','none','n/a','-','unbekannt'}:group=''
        result.append({'CSV-Symbol':r['source'],'Name':r['name'],'Ticker':target,'Gruppe':group,QUANTITY:r['quantity']})
    return pd.DataFrame(result)


def prepare(package,mapping,frame,config,*,quantity_date):
    """Explicit FULL replacement. CSV quantities cannot be changed by mapping UI."""
    table=mapping.to_dict('records') if isinstance(mapping,pd.DataFrame) else mapping
    if len(table)!=len(package['rows']):raise ValueError('Tickerzuordnung unvollständig.')
    indexed={r['CSV-Symbol']:r for r in table}
    if set(indexed)!={r['source'] for r in package['rows']} or len(indexed)!=len(table):
        raise ValueError('CSV-Zuordnung enthält fehlende oder doppelte Zeilen.')
    scan={str(r.get('Ticker') or '').strip().upper():r for r in frame.to_dict('records')}
    prior={str(r['Ticker']).strip().upper():r for r in config.get('holdings',[])}
    mapping_out=dict(config.get('pie_csv_mapping') or {});holdings=[];seen=set()
    for r in package['rows']:
        m=indexed[r['source']];target=_text(m.get('Ticker')).upper()
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9.\-]{0,23}',target) or target in seen:
            raise ValueError(r['source']+': eindeutigen Analyse-Ticker zuordnen; keine doppelten Ziel-Ticker.')
        group=_text(m.get('Gruppe')) or _text(prior.get(target,{}).get('Gruppe')) or _text(scan.get(target,{}).get('__env_sector'))
        if group.casefold() in {'nan','none','n/a','-','unbekannt'}:group=''
        holdings.append(dict(Ticker=target,Gruppe=group,**{QUANTITY:r['quantity']}))
        seen.add(target);mapping_out[r['source']]=target
    date=pd.Timestamp(quantity_date)
    if pd.isna(date) or date.date()>pd.Timestamp.now(tz='Europe/Berlin').date():
        raise ValueError('Bestandsdatum fehlt oder liegt in der Zukunft.')
    removed=sorted(set(prior)-seen)
    new_config={**config,'input_mode':'shares','holdings':holdings,'quantity_date':date.date().isoformat(),
                'pie_csv_mapping':mapping_out}
    return new_config,removed


def render_import(st,frame,state,*,key):
    """Review/apply only in session; normal Pie save persists the accepted mapping."""
    config=state.get('config') or {}
    with st.expander('Pie-Bestand aus Trading-212-CSV übernehmen',expanded=False):
        st.caption('Nach einem Rebalancing den vollständigen Pie erneut exportieren. Owned quantity ersetzt den Bestand; keine Addition und keine Transaktionsbuchung. CSV-Werte und Total werden nicht als Euro-Kurswert oder Cash übernommen: Der Export nennt keine Währung.')
        upload=st.file_uploader('Pie-CSV (Slice / Owned quantity)',type=['csv'],key=key+'_pie_csv')
        if upload is None:return
        from hashlib import sha256
        data=upload.getvalue();digest=sha256(data).hexdigest()[:16]
        try:package=parse(data)
        except ValueError as exc:st.error(str(exc));return
        st.write(f"{len(package['rows'])} Aktien · Pie im Export: {(package['total'] or {}).get('name') or 'ohne Total-Zeile'}")
        st.caption('Zuordnung einmal prüfen: identische Kürzel sind nur Vorschläge. Der CSV fehlen ISIN und Handelsplatz. Keine automatische Umstellung zwischen ADR, Aktiengattung oder Notierung. Unbekannte Kürzel bleiben leer. Bestätigte Zuordnungen werden mit dem Pie gespeichert.')
        draft=mapping_table(package,frame,config)
        edited=st.data_editor(draft,hide_index=True,use_container_width=True,
            disabled=['CSV-Symbol','Name',QUANTITY],key=key+'_csv_mapping_'+digest+'_'+str(state.get('revision',0)),
            column_config={QUANTITY:st.column_config.NumberColumn('Stückzahl im Export',format='%.12f'),
                           'Ticker':st.column_config.TextColumn('Analyse-Ticker (Notierung prüfen)')})
        date=st.date_input('Bestandsdatum dieses Exports',value=pd.Timestamp.now(tz='Europe/Berlin').date(),key=key+'_csv_date_'+digest)
        st.caption('Datum des tatsächlichen Bestands wählen; der CSV-Inhalt enthält keinen Zeitstempel. Cash bleibt unverändert und ist separat abzugleichen. Fehlende Risikogruppen lassen sich anschließend in der Bestandstabelle ergänzen.')
        try:
            updated,removed=prepare(package,edited,frame,config,quantity_date=date)
        except ValueError as exc:st.info(str(exc));return
        if removed:st.warning('Beim Ersetzen entfallen bisherige Pie-Aktien: '+', '.join(removed))
        st.caption('Vollständiger Ersatz mit '+str(len(updated['holdings']))+' Aktien. Noch nicht dauerhaft gespeichert.')
        if st.button('Vollständigen Pie-Bestand aus CSV übernehmen',key=key+'_csv_apply_'+digest):
            state['config']=updated;state['revision']=state.get('revision',0)+1
            st.session_state[key]=state
            st.rerun()
