"""Explicit advisory Pie workbench using manual holdings and existing scans."""
from hashlib import sha256
import json
import pandas as pd
from modules import pie_planner as engine


def _seed(frame,config):
    prior={str(r['Ticker']).upper():dict(r,**{'Im Pie':True}) for r in config.get('holdings',[])}
    for row in frame.to_dict('records'):
        symbol=str(row.get('Ticker') or '').strip().upper()
        if symbol and symbol not in prior:
            group=str(row.get('__env_sector') or '').strip()
            if group.casefold() in {'nan','none','n/a','-','unbekannt'}:group=''
            prior[symbol]={'Im Pie':False,'Ticker':symbol,'Gruppe':group,'Istwert':0.}
    return pd.DataFrame([prior[t] for t in sorted(prior)],columns=['Im Pie','Ticker','Gruppe','Istwert'])


def render(st,frame,*,storage,watchlist):
    if not isinstance(frame,pd.DataFrame) or frame.empty:return
    with st.expander('Pie-Planung · experimenteller Papierplan',expanded=False):
        if not st.toggle('Pie-Planung öffnen',value=False,key='pie_dc_enabled'):return
        st.caption('Signalquelle: '+str(watchlist))
        st.caption('Eigene Pie-Istwerte erfassen. Screener-Positionen und Brokerbestände werden nicht verändert. Vorschläge sind noch nicht als profitable Strategie validiert.')
        name=st.text_input('Name des Pies',value='Mein Pie',key='pie_dc_name').strip()
        if not name:st.info('Pie-Namen eingeben.');return
        owner=str(getattr(storage,'user_id','') or '')
        key='pie_dc_'+sha256((owner+'|'+name).encode()).hexdigest()[:16]
        state=st.session_state.setdefault(key,{'owner':owner,'history':{},'reviews':[],'config':{}})
        if st.button('Gespeicherten Pie laden',key=key+'_load',disabled=not owner):
            try:
                st.session_state[key]=engine.load(storage,name)
                st.session_state[key]['revision']=state.get('revision',0)+1
                st.rerun()
            except (ValueError,RuntimeError) as exc:st.error(str(exc));return
        config=state.get('config') or {};revision=state.get('revision',0)
        currency=st.selectbox('Basiswährung aller Istwerte',['EUR','USD','GBP','CHF'],index=['EUR','USD','GBP','CHF'].index(config.get('currency','EUR')),key=key+f'_currency_{revision}')
        st.caption('Alle Pie-Aktien auswählen, auch rote und im Scan fehlende. Istwert ist der aktuelle Positionswert bereits in dieser Basiswährung, nicht Stückzahl oder Aktienkurs. Keine automatische Währungsumrechnung.')
        seed=_seed(frame,config)
        seed_key=sha256(seed['Ticker'].to_json().encode()).hexdigest()[:10]
        edited=st.data_editor(seed,num_rows='dynamic',hide_index=True,use_container_width=True,
            key=key+f'_holdings_{revision}_'+seed_key,column_config={'Im Pie':st.column_config.CheckboxColumn('Im Pie',default=False),
            'Istwert':st.column_config.NumberColumn('Istwert in '+currency,min_value=0.),
            'Gruppe':st.column_config.TextColumn('Risikogruppe / Sektor')})
        chosen=edited.loc[edited['Im Pie'].fillna(False).astype(bool),['Ticker','Gruppe','Istwert']].copy()
        value_date=st.date_input('Stand der manuell eingetragenen Istwerte',value=pd.Timestamp(config.get('value_date') or pd.Timestamp.now(tz='Europe/Berlin').date()).date(),key=key+f'_value_date_{revision}')
        st.caption('Bei jeder Prüfung die Istwerte auf den tatsächlichen Brokerstand aktualisieren. Gespeicherte Vorschläge verändern die Istwerte nicht automatisch.')
        cash=st.number_input('Freie Liquidität (Pie / Verrechnungskonto) in '+currency,min_value=0.,value=float(config.get('cash',0.)),key=key+f'_cash_{revision}')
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
        try:
            proposal=engine.plan(chosen,frame,cash=cash,new_cash=new_cash,rules=rules,history=state.get('history'),currency=currency)
        except (ValueError,TypeError) as exc:st.info(str(exc));return
        st.caption('Papier-Vorschlag: kein Verkaufsauftrag. Rot allein wird nicht reduziert, frühe Drehung allein nicht aufgestockt. Zusätzliche Käufe brauchen bestätigten Trend, grüne Hauptampel und belastbares CRV. Freies Risikobudget bleibt als Cash stehen.')
        table=pd.DataFrame(proposal['rows'])
        table=table.round({'Ist %':2,'Regelziel %':2,'Vorschlag %':2,'Änderung pp':2,'Betrag Basiswährung':2,'Pie intern %':2})
        table['Signal']=table['Signal'].map({'increase':'Aufstockung prüfen','reduce':'Reduktion prüfen','hold':'Beibehalten','unknown':'Daten fehlen'})
        st.caption('Ist, Regelziel und Vorschlag beziehen sich auf Aktien plus Liquiditätsreserve. Pie intern % verteilt nur den vorgesehenen Aktienanteil auf 100 %. Die gewünschte Reserve separat vorhalten; interne Zielgewichte allein steuern sie nicht.')
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.write(f"Cash im nächsten Vorschlag: {proposal['cash_next_pct']:.1f} % · gewünschtes Regelziel: {proposal['cash_target_pct']:.1f} % · geändertes Aktienvolumen: {proposal['turnover_pct']:.1f} %")
        for warning in proposal['warnings']:st.warning(warning)
        st.caption('Regelziel ist die begrenzte längerfristige Verteilung; Vorschlag berücksichtigt Schrittgröße, Mindeständerung und verfügbares Cash. Bestehende Limitverletzungen können deshalb zunächst bestehen bleiben. Positive Beträge bedeuten Aufstockung, negative eine Reduktion im Papierplan. Kosten und Steuern sind noch nicht abgezogen.')
        st.download_button('Pie-Vorschlag als CSV',table.to_csv(index=False).encode('utf-8-sig'),file_name='CHSM_Pie_Papierplan.csv',mime='text/csv',key=key+'_csv')
        if st.button('Pie und diesen Prüfstand speichern',key=key+'_save',disabled=not owner):
            stamp=pd.Timestamp.now(tz='UTC').isoformat()
            signature=sha256(json.dumps(sorted((t,s.get('basis_date')) for t,s in proposal['signals'].items())).encode()).hexdigest()[:24]
            review=dict(key=signature,generated_at=stamp,weights={r['Ticker']:r['Vorschlag %'] for r in proposal['rows']})
            payload=dict(owner=owner,config=dict(holdings=chosen.to_dict('records'),cash=cash,currency=currency,rules=rules,value_date=value_date.isoformat()),
                         history=proposal['history'],reviews=[review])
            try:
                st.session_state[key]=engine.save(storage,name,payload)
                st.success('Pie-Prüfstand gespeichert. Keine Brokertransaktion ausgelöst.')
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
        with st.expander('Renditevergleich mit eigenen historischen Daten',expanded=False):
            st.caption('Heutige Ampeln sind kein Backtest. Hier lassen sich tatsächliche gespeicherte Papier-Prüfstände mit Halten und wöchentlicher Gleichgewichtung vergleichen. Gleicher fester Aktienkorb und gleiche Anfangsaktienquote; keine Auswahl heutiger Gewinner rückwirkend.')
            st.download_button('Vorlage für Vergleichsdaten','Datum,Ticker,TR_Index\n',file_name='CHSM_Pie_Vergleich_Vorlage.csv',mime='text/csv',key=key+'_template')
            upload=st.file_uploader('CSV mit Total-Return-Indizes inklusive Währungseffekt in '+currency,type=['csv'],key=key+'_prices')
            costs=st.number_input('Modellkosten in Basispunkten je gekauftem/verkauftem Volumen',min_value=0.,max_value=1000.,value=10.,key=key+'_costs')
            if upload is not None:
                try:
                    from modules.pie_research import compare
                    result=compare(pd.read_csv(upload),state.get('reviews') or [],equity=rules['max_equity'],cost_bps=costs)
                    st.caption(result['assumptions'])
                    st.dataframe(pd.DataFrame([{'Strategie':k,'Rendite %':v['return_pct'],'Max. Rückgang %':v['max_drawdown_pct'],'Kosten Indexpunkte':v['cost_index_points']} for k,v in result['strategies'].items()]),hide_index=True,use_container_width=True)
                    paths=pd.DataFrame({k:v['path'] for k,v in result['strategies'].items()},index=pd.to_datetime(result['dates']))
                    st.line_chart(paths)
                except (ValueError,TypeError,KeyError) as exc:st.info(str(exc))
