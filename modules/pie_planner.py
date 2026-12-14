"""Experimental Pie weights from saved scans. Pure planning, no broker/provider.

Portfolio signals are deliberately distinct from entry admission and from the
new early-reversal lamp. Targets are capped without redistributing weak-name
reductions into the last green stock. All amounts are user-supplied base values.
"""
from copy import deepcopy
from hashlib import sha256
import json
import math
import re
import pandas as pd
from modules.trade_watch import number
from modules.chart_markets import market_for,completed_day
from modules.pattern_relevance import assess

POLICY='pie_plan_v30.21dc'
DEFAULTS=dict(max_equity=90.,max_stock=10.,max_group=30.,step=2.,minimum=1.,confirmations=2,min_crv=1.5,turnover=10.)


def settings(values=None):
    p={**DEFAULTS,**(values or {})}
    for key in DEFAULTS:
        value=number(p[key])
        if value is None:raise ValueError('Ungültige Regel: '+key)
        p[key]=value
    if not (0<p['max_stock']<=p['max_group']<=100 and 0<p['max_equity']<=100
            and 0<=p['minimum']<=p['step']<=100 and p['confirmations'] in (2,3) and p['min_crv']>=1 and 0<p['turnover']<=200):
        raise ValueError('Risikogrenzen, Schrittgröße oder Bestätigungszahl ungültig.')
    p['confirmations']=int(p['confirmations'])
    return p


def signal(row,*,now=None):
    row=row or {};ticker=str(row.get('Ticker') or '').strip().upper()
    out=dict(ticker=ticker,basis_date='',state='unknown',reason='Vollständiger frischer Chartbeleg fehlt.',fresh=False)
    p=row.get('__chart_patterns')
    from modules.chart_patterns import POLICY as CHART_POLICY
    if not isinstance(p,dict) or p.get('policy')!=CHART_POLICY or not p.get('available') or p.get('ticker')!=ticker or p.get('stale'):return out
    date=str(p.get('basis_date') or '')
    try:
        expected=completed_day(pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC'),market_for(ticker)).isoformat()
        if date!=expected:return {**out,'basis_date':date,'reason':'Tagesstand nicht aktuell.'}
    except (ValueError,TypeError):return out
    bars=p.get('chart') or []
    if len(bars)<60 or str(bars[-1].get('date'))!=date:return out
    dates=[str(b.get('date') or '') for b in bars]
    if dates!=sorted(set(dates)):return out
    closes=[number(c.get('close')) for c in bars]
    if any(v is None or v<=0 for v in closes):return out
    close=closes[-1];ma50=sum(closes[-50:])/50;old50=sum(closes[-55:-5])/50
    prior_low=min(closes[-21:-1]);tol=.1*(number(p.get('atr')) or close*.01)
    price_break=close<prior_low-tol and close<closes[-2]
    bearish=any(v.get('direction')==-1 and v.get('phase')=='confirmed' and assess(p,v,'Swing')['eligible'] for v in p.get('patterns',[]))
    out.update(basis_date=date,fresh=True,price=close,ma50=ma50)
    weak_trend=close<ma50 and ma50<old50 and close/closes[-21]-1<=-.05
    if price_break or bearish or weak_trend:
        reason='Neues 20-Tage-Schlusstief.' if price_break else 'Frisches bestätigtes bärisches Muster.' if bearish else 'Unter fallender MA50 und mindestens 5 Prozent Verlust über 20 Tageskerzen.'
        return {**out,'state':'reduce','reason':reason}
    from modules.risk_calculator import risk_basis_from_row
    from modules.data_freshness import bar_date
    risk=risk_basis_from_row(row) or {}
    crv=number(risk.get('crv')) if isinstance(risk,dict) else None
    risk_date=bar_date(risk.get('data_date'))
    eligible=bool(risk.get('crv_eligible') and risk_date is not None and risk_date.isoformat()==date)
    early=row.get('__early_reversal') or {}
    stretched=bool(isinstance(early,dict) and early.get('basis_date')==date and early.get('state')=='extended')
    if close>ma50 and ma50>old50 and str(row.get('Ampel') or '').startswith('🟢') and not stretched and not row.get('__diag_setup_earnings_block',row.get('__setup_earnings_block',False)):
        return {**out,'state':'increase','reason':'Kurs über steigender MA50 und Hauptampel grün; Zielspielraum separat geprüft.',
                'crv':crv,'crv_eligible':eligible}
    return {**out,'state':'hold','reason':'Kein bestätigter Portfoliowechsel. Rote Einstiegsampel oder frühe Drehung allein verändern das Gewicht nicht.'}


def observations(history,current,*,now=None):
    """One observation per symbol and CLOSED basis date; repeated scans replace."""
    out=deepcopy(history or {})
    today=(pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')).date()
    for ticker,s in current.items():
        if not s.get('fresh') or not s.get('basis_date'):continue
        entries=out.setdefault(ticker,{})
        entries[s['basis_date']]=dict(state=s['state'],reason=s['reason'])
        out[ticker]={d:v for d,v in sorted(entries.items()) if 0<=(today-pd.Timestamp(d).date()).days<=30}
    return out


def persistence(history,ticker,current_date,state,required):
    if state not in ('increase','reduce'):return 0
    rows=sorted((d,s) for d,s in (history.get(ticker) or {}).items() if d<=current_date)
    count=0
    for d,s in reversed(rows):
        if (pd.Timestamp(current_date)-pd.Timestamp(d)).days>14 or s.get('state')!=state:break
        count+=1
        if count>=required:break
    return count


def plan(holdings,scan,*,cash=0.,new_cash=0.,rules=None,history=None,now=None,currency='EUR'):
    cfg=settings(rules);cash=number(cash);new_cash=number(new_cash)
    if cash is None or new_cash is None or min(cash,new_cash)<0:raise ValueError('Cash muss endlich und nicht negativ sein.')
    rows=holdings.to_dict('records') if isinstance(holdings,pd.DataFrame) else list(holdings or [])
    clean=[];seen=set()
    for row in rows:
        ticker=str(row.get('Ticker') or '').strip().upper();value=number(row.get('Istwert'))
        group=str(row.get('Gruppe') or '').strip()
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9.\-]{0,23}',ticker) or ticker in seen:raise ValueError('Pie-Ticker fehlen oder sind doppelt.')
        if value is None or value<0:raise ValueError(ticker+': Istwert muss endlich und nicht negativ sein.')
        if not group or group.casefold() in {'nan','none','n/a','-','unbekannt'}:raise ValueError(ticker+': Risikogruppe/Sektor eintragen.')
        seen.add(ticker);clean.append(dict(Ticker=ticker,Istwert=value,Gruppe=group,group_key=group.casefold()))
    if not clean:raise ValueError('Mindestens eine Pie-Aktie auswählen.')
    total=sum(r['Istwert'] for r in clean)+cash+new_cash
    if not math.isfinite(total) or total<=0:raise ValueError('Istwerte oder Cash müssen größer als null sein.')
    scan_rows=scan.to_dict('records') if isinstance(scan,pd.DataFrame) else list(scan or [])
    indexed={}
    for row in scan_rows:
        key=str(row.get('Ticker') or '').strip().upper()
        if key in indexed:indexed[key]=None
        else:indexed[key]=row
    signals={r['Ticker']:signal(indexed.get(r['Ticker']) or {'Ticker':r['Ticker']},now=now) for r in clean}
    hist=observations(history,signals,now=now);base=cfg['max_equity']/len(clean)
    for row in clean:
        s=signals[row['Ticker']];cur=row['Istwert']/total*100
        count=persistence(hist,row['Ticker'],s['basis_date'],s['state'],cfg['confirmations'])
        mature=count>=cfg['confirmations'];reason=s['reason'];target=cur
        if s['state']=='reduce' and mature:target=base*.5;reason+=' In mehreren Tagesständen bestätigt.'
        elif s['state']=='increase' and mature:
            if s.get('crv') is not None and s['crv']>=cfg['min_crv'] and s.get('crv_eligible'):
                target=base*1.25
            else:reason='Keine Aufstockung: belastbarer aktueller Zielspielraum fehlt oder CRV liegt unter der Regelgrenze.'
        elif s['state'] in ('increase','reduce'):
            reason+=f' Bestätigung {count}/{cfg["confirmations"]}; Gewicht vorerst unverändert.'
        row.update(current=cur,target=min(target,cfg['max_stock']),signal=s['state'],reason=reason,count=count,basis=s['basis_date'])
        if target<cur and s['state']=='increase':row['reason']+=' Bestand liegt bereits über dem Regelziel; keine weitere Aufstockung.'
        if cur>cfg['max_stock']:row['reason']+=' Einzelwertgrenze überschritten; Risikoreduktion prüfen.'
    groups={r['group_key'] for r in clean}
    for group in groups:
        members=[r for r in clean if r['group_key']==group];weight=sum(r['target'] for r in members)
        if weight>cfg['max_group']:
            for r in members:r['target']*=cfg['max_group']/weight;r['reason']+=' Gruppengrenze begrenzt das Regelziel.'
    weight=sum(r['target'] for r in clean)
    if weight>cfg['max_equity']:
        for r in clean:r['target']*=cfg['max_equity']/weight;r['reason']+=' Aktienquote begrenzt das Regelziel.'
    # Sell-side step first. A weak name already below its target is never bought.
    for r in clean:
        if r['signal']!='increase':r['target']=min(r['target'],r['current'])
        delta=r['target']-r['current'];delta=max(-cfg['step'],min(cfg['step'],delta))
        if abs(delta)<cfg['minimum']-1e-9:delta=0.
        r['next']=r['current']+min(0.,delta)
        r['buy']=max(0.,delta)
    for group in groups:
        members=[r for r in clean if r['group_key']==group]
        headroom=max(0.,cfg['max_group']-sum(r['next'] for r in members))
        desired=sum(r['buy'] for r in members)
        if desired>headroom:
            for r in members:r['buy']*=headroom/desired
    available=min(100.-sum(r['next'] for r in clean),max(0.,cfg['max_equity']-sum(r['next'] for r in clean)))
    buys=sum(r['buy'] for r in clean)
    if buys>available:
        for r in clean:r['buy']*=max(0.,available)/buys
    for r in clean:
        if r['buy']<cfg['minimum']-1e-9:r['buy']=0.
        r['next']+=r['buy']
    budget=cfg['turnover']
    ordered=sorted(clean,key=lambda r:(r['next']>=r['current'],-abs(r['next']-r['current']),r['Ticker']))
    for r in ordered:
        delta=r['next']-r['current'];take=min(abs(delta),budget)
        if take<cfg['minimum']-1e-9:take=0.
        if take<abs(delta)-1e-9:r['reason']+=' Umsetzung durch Gesamtvolumengrenze begrenzt.'
        r['next']=r['current']+(take if delta>0 else -take)
        budget-=take
    output=[]
    for r in clean:
        delta=r['next']-r['current']
        output.append({'Ticker':r['Ticker'],'Gruppe':r['Gruppe'],'Ist %':r['current'],'Regelziel %':r['target'],
            'Vorschlag %':r['next'],'Änderung pp':delta,'Betrag Basiswährung':delta/100*total,'Signal':r['signal'],
            'Bestätigte Stände':r['count'],'Tagesbasis':r['basis'],'Begründung':r['reason']})
    equity_next=sum(r['Vorschlag %'] for r in output)
    if equity_next>0:
        units=[r['Vorschlag %']/equity_next*10000 for r in output]
        rounded=[math.floor(v) for v in units]
        remainder=10000-sum(rounded)
        order=sorted(range(len(output)),key=lambda i:(-(units[i]-rounded[i]),output[i]['Ticker']))
        for i in order[:remainder]:rounded[i]+=1
        for i,r in enumerate(output):r['Pie intern %']=rounded[i]/100
    else:
        for r in output:r['Pie intern %']=None
    warnings=[]
    if any(not s['fresh'] for s in signals.values()):warnings.append('Mindestens ein Pie-Wert fehlt im frischen Scan. Unbekannte Signale erzeugen keine Käufe; Risikogrenzen können dennoch Reduktionsbedarf zeigen.')
    if any(r['next']>cfg['max_stock']+1e-8 for r in clean):warnings.append('Einzelwertgrenze im nächsten Schritt noch überschritten; Regelziel benötigt weitere Schritte oder gesonderte Risikoprüfung.')
    if any(sum(r['next'] for r in clean if r['group_key']==g)>cfg['max_group']+1e-8 for g in groups):warnings.append('Gruppengrenze im nächsten Schritt noch überschritten; keine zusätzlichen Käufe in dieser Gruppe.')
    if sum(r['next'] for r in clean)>cfg['max_equity']+1e-8:warnings.append('Aktienquote im nächsten Schritt noch über dem Limit; keine zusätzliche Aktienaufstockung.')
    return dict(policy=POLICY,currency=currency,total=total,rows=output,signals=signals,history=hist,rules=cfg,warnings=warnings,
                cash_current_pct=(cash+new_cash)/total*100,cash_target_pct=100-sum(r['target'] for r in clean),
                cash_next_pct=100-sum(r['next'] for r in clean),turnover_pct=sum(abs(r['next']-r['current']) for r in clean))


def namespace(name):return 'pie_plan_v1::'+sha256(str(name).strip().encode()).hexdigest()[:20]


def load(storage,name):
    owner=str(getattr(storage,'user_id','') or '')
    if not owner:raise ValueError('Keine eindeutige Nutzerzuordnung; keine gespeicherten Pies laden.')
    if callable(getattr(storage,'load_result',None)):
        result=storage.load_result(namespace(name),force_refresh=True)
        if not result.ok:raise RuntimeError('Pie-Speicher nicht lesbar; vorhandenen Prüfstand nicht überschreiben.')
        data=result.data if result.found else None
    else:
        data=storage.load_namespace(namespace(name),default=None)
    if data is None:return dict(owner=owner,history={},reviews=[])
    if not isinstance(data,dict) or data.get('owner')!=owner or data.get('policy')!=POLICY:raise ValueError('Pie-Speicher nicht eindeutig zuordenbar.')
    return deepcopy(data)


def save(storage,name,data):
    owner=str(getattr(storage,'user_id','') or '')
    if not owner or data.get('owner')!=owner:raise ValueError('Pie-Nutzerzuordnung fehlt.')
    prior=load(storage,name)
    merged=deepcopy(data)
    history=deepcopy(prior.get('history') or {})
    for symbol,entries in (data.get('history') or {}).items():history.setdefault(symbol,{}).update(entries)
    merged['history']=history
    reviews={r['key']:r for r in prior.get('reviews',[]) if r.get('key')}
    for r in data.get('reviews',[]):reviews[r['key']]=r
    merged['reviews']=sorted(reviews.values(),key=lambda r:r['generated_at'])[-90:]
    merged['policy']=POLICY
    if not storage.save_namespace(namespace(name),deepcopy(merged)):raise RuntimeError('Pie-Prüfstand konnte nicht gespeichert werden.')
    return merged
