"""Explicit advisory Pie workbench using fractional holdings and existing scans."""
from hashlib import sha256
import json
import pandas as pd
from modules import pie_planner as engine
from modules import pie_valuation as valuation
from modules import pie_directory as directory
from modules.pie_groups import resolve as resolve_group, text as group_text, fill_missing
from modules.pie_explanation import explain, RANK_COLUMN, CHECK_COLUMN


def _seed(frame,config):
    scan={str(r.get('Ticker') or '').strip().upper():r for r in frame.to_dict('records')}
    prior={str(r['Ticker']).strip().upper():{'Im Pie':True,'Ticker':str(r['Ticker']).strip().upper(),
           'Gruppe':resolve_group(r,scan.get(str(r['Ticker']).strip().upper())),valuation.QUANTITY:r.get(valuation.QUANTITY)} for r in config.get('holdings',[])}
    for row in frame.to_dict('records'):
        symbol=str(row.get('Ticker') or '').strip().upper()
        if symbol and symbol not in prior:
            group=resolve_group(scan=row)
            prior[symbol]={'Im Pie':False,'Ticker':symbol,'Gruppe':group,valuation.QUANTITY:0.}
    result=pd.DataFrame([prior[t] for t in sorted(prior)],columns=['Im Pie','Ticker','Gruppe',valuation.QUANTITY])
    result[valuation.QUANTITY]=pd.to_numeric(result[valuation.QUANTITY],errors='coerce').astype(float)
    return result



def render(st,frame,*,storage,watchlist,fx_resolver=None):
    if not isinstance(frame,pd.DataFrame):frame=pd.DataFrame()
    with st.expander('Pie-Planung · experimenteller Papierplan',expanded=False):
        if not st.toggle('Pie-Planung öffnen',value=False,key='pie_dc_enabled'):return
        st.caption('Signalquelle: '+str(watchlist))
        st.caption('Eigene Bruchstückzahlen erfassen. Screener-Positionen und Brokerbestände werden nicht verändert. Vorschläge sind noch nicht als profitable Strategie validiert.')
        owner=str(getattr(storage,'user_id','') or '')
        catalog_key='pie_directory_dh_'+sha256(owner.encode()).hexdigest()[:16]
        if catalog_key not in st.session_state:
            try:st.session_state[catalog_key]=directory.read(storage)
            except (ValueError,RuntimeError) as exc:
                st.warning(str(exc));st.session_state[catalog_key]={'names':[],'last_name':''}
        catalog=st.session_state[catalog_key]
        if st.button('Gespeicherte Pies aktualisieren',key=catalog_key+'_refresh',disabled=not owner):
            try:st.session_state[catalog_key]=directory.read(storage);st.rerun()
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
        names=catalog.get('names') or []
        if names:
            options=['Neuer Pie / Name eingeben']+names
            default=catalog.get('last_name')
            selected=st.selectbox('Gespeicherte Pies',options,index=options.index(default) if default in names else 0,key=catalog_key+'_selection')
            if selected!=st.session_state.get(catalog_key+'_previous_selection'):
                st.session_state[catalog_key+'_previous_selection']=selected
                if selected in names:st.session_state['pie_dc_name']=selected
        name=st.text_input('Name des Pies',value=catalog.get('last_name') or 'Mein Pie',key='pie_dc_name').strip()
        st.caption('Der Pie-Name ist unabhängig vom Watchlist- oder CSV-Namen. Ältere Pies einmal unter ihrem bisherigen genauen Namen laden; danach erscheinen sie in der Auswahl.')
        if not name:st.info('Pie-Namen eingeben.');return
        key='pie_dc_'+sha256((owner+'|'+name).encode()).hexdigest()[:16]
        new_session=key not in st.session_state
        state=st.session_state.setdefault(key,{'owner':owner,'history':{},'reviews':[],'config':{}})
        if new_session and directory.supported(storage):
            try:
                loaded=engine.load(storage,name)
                if loaded.get('config'):
                    loaded['revision']=state.get('revision',0)+1
                    st.session_state[key]=state=loaded
                    st.success('Gespeicherten Pie „'+name+'“ geladen.')
                    try:st.session_state[catalog_key]=directory.remember(storage,name)
                    except (ValueError,RuntimeError) as exc:st.warning(str(exc))
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
        if st.button('Gespeicherten Pie laden',key=key+'_load',disabled=not owner):
            try:
                loaded=directory.load_book(storage,name)
                loaded['revision']=state.get('revision',0)+1
                st.session_state[key]=loaded
                try:st.session_state[catalog_key]=directory.remember(storage,name)
                except (ValueError,RuntimeError) as exc:st.warning(str(exc))
                st.rerun()
            except (ValueError,RuntimeError) as exc:st.error(str(exc));return
        if state.get('config'):
            st.caption('Geöffneter Pie: '+name+' · '+str(len(state['config'].get('holdings',[])))+' erfasste Aktien. CSV erneut nur zum Bestandsabgleich nach tatsächlichen Änderungen verwenden.')
        config=state.get('config') or {};revision=state.get('revision',0)
        from modules.pie_csv_import import render_import
        render_import(st,frame,state,key=key)
        currency=st.selectbox('Basiswährung der Pie-Bewertung',['EUR','USD','GBP','CHF'],index=['EUR','USD','GBP','CHF'].index(config.get('currency','EUR')),key=key+f'_currency_{revision}')
        st.caption('Alle Pie-Aktien auswählen, auch rote und im Scan fehlende. Stückzahl ist die tatsächliche Anzahl inklusive Bruchstücken. Werte werden aus gespeicherten abgeschlossenen Tageskursen berechnet; keine zusätzlichen Yahoo-Abfragen.')
        if any('Istwert' in r and valuation.QUANTITY not in r for r in config.get('holdings',[])):
            st.info('Dieser Pie enthält bisher manuelle Istwerte. Bitte die tatsächlichen Stückzahlen ergänzen. Alte Euro-Werte werden weder umgerechnet noch als Stückzahl übernommen.')
        if currency != config.get('currency',currency):
            st.warning('Basiswährung geändert: Liquidität in der neuen Währung eingeben. Der bisherige Cashbetrag wird nicht automatisch umgerechnet.')
        seed=_seed(frame,config)
        seed_key=sha256(seed['Ticker'].to_json().encode()).hexdigest()[:10]
        edited=st.data_editor(seed,num_rows='dynamic',hide_index=True,use_container_width=True,
            key=key+f'_shares_df_{revision}_'+seed_key,column_config={'Im Pie':st.column_config.CheckboxColumn('Im Pie',default=False),
            valuation.QUANTITY:st.column_config.NumberColumn('Stückzahl inkl. Bruchstücke',min_value=0.,format='%.12f'),
            'Gruppe':st.column_config.TextColumn('Risikogruppe / Sektor')})
        chosen=edited.loc[edited['Im Pie'].fillna(False).astype(bool),['Ticker','Gruppe',valuation.QUANTITY]].copy()
        quantity_date=st.date_input('Bestand zuletzt mit dem Broker abgeglichen',value=pd.Timestamp(config.get('quantity_date') or pd.Timestamp.now(tz='Europe/Berlin').date()).date(),key=key+f'_quantity_date_{revision}')
        st.caption('Stückzahlen nach tatsächlichen Käufen, Verkäufen, Splits oder Wiederanlagen aktualisieren. Kursänderungen allein erfordern keine Änderung. Papier-Vorschläge ändern den Bestand nie automatisch.')
        cash=st.number_input('Freie Liquidität (Pie / Verrechnungskonto) in '+currency,min_value=0.,value=float(config.get('cash',0.)) if currency==config.get('currency',currency) else 0.,key=key+f'_cash_{revision}_{currency}')
        new_cash=st.number_input('Zusätzliche Einzahlung für diese Planung in '+currency,min_value=0.,value=0.,key=key+'_new_cash')
        cfg=config.get('rules') or engine.DEFAULTS
        with st.expander('Gewichtungsregeln · Startwerte für den Test',expanded=False):
            st.caption('Fester wöchentlicher Prüftermin als Arbeitsweise. Zwei oder drei unterschiedliche abgeschlossene Tagesstände sind nötig; mehrmaliges Scannen derselben Kerze zählt einmal. Einzelne Strukturbrüche unabhängig vom Pie gesondert prüfen.')
            rules={}
            for field,label,low,high in [('max_equity','Maximale Aktienquote %',1.,100.),('max_stock','Maximal je Aktie %',1.,100.),
                ('max_group','Maximal je Risikogruppe %',1.,100.),('step','Maximale Änderung pro Prüfung in Prozentpunkten',.1,100.),
                ('minimum','Mindeständerung in Prozentpunkten',0.,100.),('turnover','Maximales gesamtes Änderungsvolumen % je Prüfung',.1,200.),('min_crv','Mindest-CRV für Aufstockungsprüfung',1.,10.)]:
                rules[field]=st.number_input(label,min_value=low,max_value=high,value=float(cfg[field]),key=key+f'_{field}_{revision}')
            rules['confirmations']=st.selectbox('Erforderliche unterschiedliche Tagesstände',[2,3],index=[2,3].index(int(cfg['confirmations'])),key=key+f'_confirm_{revision}')
        missing_groups=sum(not group_text(v) for v in chosen['Gruppe'])
        if missing_groups:
            st.info(f'{missing_groups} ausgewählte Pie-Aktien ohne Risikogruppe/Sektor. Vorhandene Scan-Sektoren werden automatisch ergänzt; der CSV-Export enthält keine Sektoren.')
            common=st.text_input('Gemeinsame Risikogruppe für die fehlenden Angaben',value='',placeholder='z. B. Software / Technologie',key=key+'_common_group')
            st.caption(f"Eigene Risikogruppe für die ausgewählten Aktien ohne Angabe. Bestehende Gruppen bleiben erhalten. Nur passend zusammengehörende Titel gemeinsam zuordnen: Für die gemeinsame Gruppe gilt die eingestellte Grenze von {rules['max_group']:.1f} % des Strategiekapitals. Noch nicht dauerhaft gespeichert.")
            if st.button('Fehlende Gruppen ergänzen',key=key+'_fill_groups'):
                try:
                    filled=valuation.clean_holdings(fill_missing(chosen,common))
                    state['config']=dict(config,holdings=filled,input_mode='shares',cash=cash,currency=currency,
                        quantity_date=quantity_date.isoformat(),rules=rules)
                    state['revision']=revision+1
                    st.session_state[key]=state
                    st.rerun()
                except ValueError as exc:st.info(str(exc))
        try:
            clean=valuation.clean_holdings(chosen)
            if quantity_date > pd.Timestamp.now(tz='Europe/Berlin').date():
                raise ValueError('Bestandsdatum darf nicht in der Zukunft liegen.')
        except (ValueError,TypeError) as exc:st.info(str(exc));return
        # Holdings can be saved even when quote/FX data is unavailable. Migration
        # is explicit and never invents shares from a legacy monetary value.
        saved_config=dict(config,input_mode='shares',holdings=clean,cash=cash,currency=currency,
                          rules=rules,quantity_date=quantity_date.isoformat())
        prior_reviews=[dict(r,currency=r.get('currency',config.get('currency','EUR'))) for r in state.get('reviews',[])]
        from modules.pie_units import render as render_units
        valuation_frame=render_units(st,clean,frame,state,saved_config,key=key)
        st.info('Für die nächste Signalbestätigung: nach der Auswertung unten „Pie und diesen Prüfstand speichern“ anklicken. „Bestand und Regeln speichern“ sichert nur Eingaben und bisherige Prüfstände, nicht den gerade berechneten Tagesstand.')
        if st.button('Bestand und Regeln speichern',key=key+'_save_shares',disabled=not owner):
            try:
                st.session_state[key]=directory.save_book(storage,name,dict(owner=owner,config=saved_config,revision=revision,
                    history=state.get('history') or {},reviews=prior_reviews))
                _saved_feedback(st,storage,name,st.session_state[key],catalog_key)
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
        needed=valuation.required_currencies(clean,valuation_frame,currency=currency)
        fx=None
        if needed and fx_resolver is not None:
            try:
                fx=dict(fx_resolver(needed,base_currency=currency),base_currency=currency)
            except Exception:
                st.warning('Wechselkurse nicht verfügbar. Fremdwährungsbestände bleiben unbewertet.')
        marked=valuation.value(clean,valuation_frame,currency=currency,fx=fx)
        st.caption('Bewertung = Stückzahl × nativer Tagesschluss × Einheitenfaktor × Wechselkurs. GBp/GBX werden durch 100 in GBP umgerechnet. ECB-Kurse sind datierte Referenzwerte (12h Cache), keine Live-Devisenkurse; maximal sieben Kalendertage alt.')
        st.dataframe(pd.DataFrame(marked['rows']),hide_index=True,use_container_width=True)
        if not marked['ok']:
            st.warning('Gesamtbewertung und Gewichtung gesperrt: mindestens ein Bestand hat keinen verwendbaren Kurs oder Wechselkurs. Fehlende Werte werden nicht als null behandelt.')
            for error in marked['errors']:st.info(error)
            with st.expander('Pie-Kursdiagnose · ohne neue Provider-Abfrage',expanded=False):
                report=valuation.diagnose(clean,valuation_frame)
                st.json(report)
                st.download_button('Pie-Kursdiagnose herunterladen',json.dumps(report,ensure_ascii=False,default=str).encode('utf-8'),file_name='CHSM_Pie_Kursdiagnose.json',mime='application/json',key=key+'_quote_diagnosis')
            return
        st.write(f"Aktienwert aus Tageskursen: {marked['total']:.2f} {currency} · Liquidität separat: {cash:.2f} {currency}")
        try:
            proposal=engine.plan(marked['holdings'],valuation_frame,cash=cash,new_cash=new_cash,rules=rules,history=state.get('history'),currency=currency)
        except (ValueError,TypeError) as exc:st.info(str(exc));return
        st.caption('Experimenteller Papierplan nach Entwicklungsregeln v30.21dj. Einstiegsampeln steuern diese Gewichtung nicht. Stabilisierung bleibt ohne signalbedingte Reduktion; neue Strukturbrüche und weitere Verschlechterung werden getrennt geprüft. Frühe Erholung braucht mehrere belegte Hinweise, aktuellen Zielspielraum und relative Führung für eine begrenzte Wiederaufstockung.')
        table=pd.DataFrame(explain(proposal,state.get('history')))
        if st.session_state.pop(key+'_saved_check_feedback',False):
            _saved_feedback(st,storage,name,state,catalog_key)
        table=table.round({'Ist %':2,'Regelziel %':2,'Vorschlag %':2,'Änderung pp':2,'Betrag Basiswährung':2,'Pie intern %':2,'Pie-Rang %':1,'Kursentwicklung 5T %':2,'Kursentwicklung 20T %':2})
        table=table.drop(columns=['Signal'])
        table=table.rename(columns={'Pie-Rang %':RANK_COLUMN})
        unsaved=sum(table['Prüfstand']=='Aktueller Tagesstand noch nicht gespeichert')
        if unsaved:
            st.warning(f'{unsaved} aktuelle Tagesstände noch nicht gespeichert. Die Bestätigung enthält bereits diese Vorschau. Unten „Pie und diesen Prüfstand speichern“ anklicken, damit sie beim nächsten Laden verfügbar bleibt.')
        else:
            st.caption('Alle verwendbaren aktuellen Tagesstände sind bereits gespeichert; dieselbe Tagesbasis zählt auch bei erneutem Scannen nur einmal.')
        st.caption('Bestätigung 1/2 bedeutet: ein passender Tagesstand, zwei erforderlich. Ein weiterer abgeschlossener Tagesstand mit gleichem Entwicklungszustand kann die Bestätigung ergänzen. Ein Zustandswechsel startet die Zählung neu; 2/2 allein garantiert keine Gewichtsänderung.')
        st.caption('Ist, Regelziel und Vorschlag beziehen sich auf Aktien plus Liquiditätsreserve. Pie intern % verteilt nur den vorgesehenen Aktienanteil auf 100 %. Die gewünschte Reserve separat vorhalten; interne Zielgewichte allein steuern sie nicht.')
        st.dataframe(table,hide_index=True,use_container_width=True,column_order=['Ticker','Entwicklung','Ist %','Vorschlag %','Änderung pp','Bestätigung','Nächster Schritt',CHECK_COLUMN,'Prüfstand','Änderungsgrund',RANK_COLUMN,'Begründung'])
        st.caption('Relative Kursstärke im Pie: 100 = stärkster, 0 = schwächster Vergleichswert im gewählten Aktienkorb. Basis ist der Durchschnitt der Kursveränderungen über fünf und 20 gemeinsame Handelstage in Handelswährung, ohne Dividenden/FX. Keine Gesamtbewertung der Chartqualität oder Gewinnwahrscheinlichkeit. Der Rang allein erzeugt keine Käufe. Risikogrenzen können unabhängig vom Entwicklungszustand eine Reduktion begründen.')
        if st.toggle('Ausführliche Prüftabelle anzeigen',value=False,key=key+'_full_table_dj'):
            st.dataframe(table,hide_index=True,use_container_width=True)
        st.write(f"Cash im nächsten Vorschlag: {proposal['cash_next_pct']:.1f} % · gewünschtes Regelziel: {proposal['cash_target_pct']:.1f} % · geändertes Aktienvolumen: {proposal['turnover_pct']:.1f} %")
        for warning in proposal['warnings']:st.warning(warning)
        st.caption('Regelziel ist die begrenzte längerfristige Verteilung; Vorschlag berücksichtigt Schrittgröße, Mindeständerung und verfügbares Cash. Bestehende Limitverletzungen können deshalb zunächst bestehen bleiben. Positive Beträge bedeuten Aufstockung, negative eine Reduktion im Papierplan. Kosten und Steuern sind noch nicht abgezogen.')
        st.download_button('Pie-Vorschlag als CSV',table.to_csv(index=False).encode('utf-8-sig'),file_name='CHSM_Pie_Papierplan.csv',mime='text/csv',key=key+'_csv')
        if st.button('Pie und diesen Prüfstand speichern',key=key+'_save',disabled=not owner):
            stamp=pd.Timestamp.now(tz='UTC').isoformat()
            signature=sha256(json.dumps([engine.SIGNAL_POLICY,currency,sorted((t,s.get('basis_date')) for t,s in proposal['signals'].items())]).encode()).hexdigest()[:24]
            development={t:{k:s.get(k) for k in ['basis_date','regime','state','rank','peer_window','ret5','ret20','hint_families']} for t,s in proposal['signals'].items()}
            review=dict(key=signature,generated_at=stamp,currency=currency,signal_policy=engine.SIGNAL_POLICY,development=development,weights={r['Ticker']:r['Vorschlag %'] for r in proposal['rows']},
                        valuation=dict(rows=marked['rows'],total=marked['total'],quantity_date=quantity_date.isoformat(),
                                       fx_snapshot_id=(fx or {}).get('snapshot_id','')))
            payload=dict(owner=owner,config=saved_config,revision=revision,history=proposal['history'],reviews=prior_reviews+[review])
            try:
                st.session_state[key]=directory.save_book(storage,name,payload)
                st.session_state[key+'_saved_check_feedback']=True
                st.rerun()
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
        with st.expander('Renditevergleich mit eigenen historischen Daten',expanded=False):
            st.caption('Heutige Zustände sind kein Backtest. Hier werden nur Prüfstände der aktuellen Entwicklungsregeln verglichen; alte Regelversionen bleiben gespeichert, werden aber nicht vermischt. Hier lassen sich tatsächliche gespeicherte Papier-Prüfstände mit Halten und wöchentlicher Gleichgewichtung vergleichen. Gleicher fester Aktienkorb und gleiche Anfangsaktienquote; keine Auswahl heutiger Gewinner rückwirkend.')
            st.download_button('Vorlage für Vergleichsdaten','Datum,Ticker,TR_Index\n',file_name='CHSM_Pie_Vergleich_Vorlage.csv',mime='text/csv',key=key+'_template')
            upload=st.file_uploader('CSV mit Total-Return-Indizes inklusive Währungseffekt in '+currency,type=['csv'],key=key+'_prices')
            costs=st.number_input('Modellkosten in Basispunkten je gekauftem/verkauftem Volumen',min_value=0.,max_value=1000.,value=10.,key=key+'_costs')
            if upload is not None:
                try:
                    from modules.pie_research import compare
                    result=compare(pd.read_csv(upload),[r for r in prior_reviews if r['currency']==currency and r.get('signal_policy')==engine.SIGNAL_POLICY],equity=rules['max_equity'],cost_bps=costs)
                    st.caption(result['assumptions'])
                    st.dataframe(pd.DataFrame([{'Strategie':k,'Rendite %':v['return_pct'],'Max. Rückgang %':v['max_drawdown_pct'],'Kosten Indexpunkte':v['cost_index_points']} for k,v in result['strategies'].items()]),hide_index=True,use_container_width=True)
                    paths=pd.DataFrame({k:v['path'] for k,v in result['strategies'].items()},index=pd.to_datetime(result['dates']))
                    st.line_chart(paths)
                except (ValueError,TypeError,KeyError) as exc:st.info(str(exc))


def _saved_feedback(st,storage,name,book,catalog_key):
    if book.get('_directory'):st.session_state[catalog_key]=book['_directory']
    st.success('Pie „'+name+'“ gespeichert und erfolgreich zurückgelesen. Keine Brokertransaktion ausgelöst.')
    if book.get('_directory_warning'):st.warning(book['_directory_warning'])
    backend=str(book.get('_book_backend') or getattr(storage,'last_backend','') or '')
    if backend:st.caption('Speicherquelle: '+backend)
