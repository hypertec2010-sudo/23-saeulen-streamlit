"""Offline pre-tax comparison from supplied base-currency total-return indices.

Signals only execute at the CLOSE of the next supplied date. No history is
invented from today's screen. Cash earns zero; costs are user-specified bps
on both sides' traded notional. Fixed membership for all three comparisons.
"""
import pandas as pd
from modules.trade_watch import number


def compare(indices,reviews,*,equity=90.,cost_bps=10.):
    if not isinstance(indices,pd.DataFrame) or not {'Datum','Ticker','TR_Index'}<=set(indices):
        raise ValueError('CSV benötigt Datum, Ticker, TR_Index in gemeinsamer Basiswährung.')
    f=indices.copy();f['Datum']=pd.to_datetime(f['Datum'],format='%Y-%m-%d',errors='raise').dt.normalize()
    if f['Datum'].isna().any() or f['Datum'].dt.tz is not None:raise ValueError('Eindeutige Tagesdaten ohne Zeitzonenoffset eintragen.')
    f['Ticker']=f['Ticker'].astype(str).str.strip().str.upper()
    f['TR_Index']=pd.to_numeric(f['TR_Index'],errors='raise')
    if f.duplicated(['Datum','Ticker']).any() or not f['TR_Index'].map(lambda x:number(x) is not None and x>0).all():
        raise ValueError('Doppelte/ungültige Indexwerte.')
    prices=f.pivot(index='Datum',columns='Ticker',values='TR_Index').sort_index()
    if len(prices)<3 or prices.isna().any().any():raise ValueError('Mindestens drei vollständige gemeinsame Datumsstände nötig.')
    equity=number(equity);cost_bps=number(cost_bps)
    if equity is None or not 0<equity<=100 or number(cost_bps) is None or not 0<=cost_bps<=1000:raise ValueError('Quote/Kosten ungültig.')
    symbols=set(prices.columns);schedule={}
    for r in reviews:
        weights=r.get('weights') or {}
        if set(weights)!=symbols:raise ValueError('Vergleich benötigt denselben vollständigen Aktienkorb in jedem Prüfstand und in den Indizes.')
        try:date=pd.Timestamp(r['generated_at']).tz_localize(None).normalize()
        except (ValueError,TypeError,KeyError):raise ValueError('Zeitstempel eines Prüfstands fehlt.')
        if any(number(v) is None or v<0 for v in weights.values()) or sum(weights.values())>100+1e-8:
            raise ValueError('Historische Zielgewichte ungültig.')
        if date in schedule:raise ValueError('Mehrere unterschiedliche Prüfstände am selben Datum; zuerst eindeutig auswählen.')
        schedule[date]=dict(weights)
    if len(schedule)<2:raise ValueError('Mindestens zwei tatsächliche datierte Papier-Prüfstände nötig; heutige Ampeln sind kein historischer Ersatz.')
    if max(schedule)<prices.index[0] or min(schedule)>=prices.index[-1]:raise ValueError('Prüfstände und Indexzeitraum überlappen nicht ausführbar.')
    baseline={s:equity/len(symbols)/100 for s in symbols}
    outputs={}
    for strategy in ('Halten','Wöchentlich gleichgewichten','Pie-Regeln'):
        values={s:100.*w for s,w in baseline.items()};cash=100.-sum(values.values());path=[];last_signal=None;cost_sum=0.;turnover_sum=0.
        for i,date in enumerate(prices.index):
            if i:
                for s in symbols:values[s]*=float(prices[s].iloc[i]/prices[s].iloc[i-1])
            target=None
            if i and strategy=='Wöchentlich gleichgewichten' and date.isocalendar()[:2]!=prices.index[i-1].isocalendar()[:2]:target=baseline
            if i and strategy=='Pie-Regeln':
                available=[d for d in schedule if d<date]
                latest=max(available) if available else None
                if latest is not None and latest!=last_signal:
                    target={s:schedule[latest][s]/100 for s in symbols};last_signal=latest
            wealth=sum(values.values())+cash
            if target is not None:
                traded=sum(abs(wealth*target[s]-values[s]) for s in symbols)
                cost=traded*cost_bps/10000.;net=wealth-cost
                turnover_sum+=traded;cost_sum+=cost
                values={s:net*target[s] for s in symbols};cash=net*(1-sum(target.values()));wealth=net
            path.append(wealth)
        series=pd.Series(path,index=prices.index)
        outputs[strategy]=dict(return_pct=(series.iloc[-1]/series.iloc[0]-1)*100,
            max_drawdown_pct=float(((series/series.cummax())-1).min()*100),cost_index_points=cost_sum,
            traded_index_points=turnover_sum,path=series.tolist())
    return dict(dates=[d.date().isoformat() for d in prices.index],strategies=outputs,
                assumptions='Papiermodell vor Steuern, Nullzins auf Cash, gleiche Anfangsaktienquote; Ausführung erst am nächsten gelieferten Schlussstand. Indizes müssen Total Return inklusive Währungseffekt abbilden.')
