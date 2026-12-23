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
from modules.pie_regime import SIGNAL_POLICY, classify, peers, LABELS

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
    return classify(row,now=now)


def observations(history,current,*,now=None):
    """One observation per symbol and CLOSED basis date; repeated scans replace."""
    out=deepcopy(history or {})
    today=(pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')).date()
    for ticker,s in current.items():
        if not s.get('fresh') or not s.get('basis_date'):continue
        entries=out.setdefault(ticker,{})
        entries[s['basis_date']]=dict(state=s['state'],reason=s['reason'],regime=s.get('regime'),signal_policy=SIGNAL_POLICY)
        out[ticker]={d:v for d,v in sorted(entries.items()) if 0<=(today-pd.Timestamp(d).date()).days<=30}
    return out


def persistence(history,ticker,current_date,state,required,regime=None):
    if state not in ('increase','reduce'):return 0
    rows=sorted((d,s) for d,s in (history.get(ticker) or {}).items() if d<=current_date)
    count=0
    for d,s in reversed(rows):
        if ((pd.Timestamp(current_date)-pd.Timestamp(d)).days>14 or s.get('state')!=state
                or s.get('signal_policy')!=SIGNAL_POLICY or (regime is not None and s.get('regime')!=regime)):break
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
    signals=peers({r['Ticker']:signal(indexed.get(r['Ticker']) or {'Ticker':r['Ticker']},now=now) for r in clean})
    hist=observations(history,signals,now=now);base=cfg['max_equity']/len(clean)
    for row in clean:
        s=signals[row['Ticker']];cur=row['Istwert']/total*100
        count=persistence(hist,row['Ticker'],s['basis_date'],s['state'],cfg['confirmations'],s.get('regime'))
        mature=count>=cfg['confirmations'];reason=s['reason'];target=cur
        if s['state']=='reduce' and mature:
            target=min(cur,base*.5);reason+=' In mehreren Tagesständen unter der neuen Regel bestätigt.'
        elif s['state']=='increase' and mature:
            if s.get('crv') is not None and s['crv']>=cfg['min_crv'] and s.get('crv_eligible'):
                rank=s.get('rank');leader=rank is not None and rank>=100*2/3-1e-9 and s.get('peer_advantage',0)>.5
                if s.get('regime')=='recovery':
                    if leader:
                        target=max(cur,base*.75)
                        reason+=(' Bestehendes Gewicht erreicht bereits das begrenzte Erholungsziel; keine zusätzliche Wiederaufstockung.' if cur>=base*.75 else ' Relativ führend im gemeinsamen Pie-Fenster; begrenzte Wiederaufstockung bis 0,75× Referenzgewicht.')
                    else:reason+=' Noch keine Wiederaufstockung: belastbarer relativer Führungshinweis im vollständigen Pie fehlt.'
                elif rank is not None and rank<100/3-1e-9:
                    reason+=' Keine zusätzliche Aufstockung im unteren Pie-Drittel; der Rang allein löst keine Reduktion aus.'
                else:
                    target=max(cur,base*(1.25 if leader else 1.))
                    reason+=(' Relativ führend: bis 1,25× Referenzgewicht.' if leader else ' Bis Referenzgewicht; keine zusätzliche Rangübergewichtung.')
            else:reason+=' Keine Aufstockung: belastbarer aktueller Zielspielraum fehlt oder CRV liegt unter der Regelgrenze.'
        elif s['state'] in ('increase','reduce'):
            reason+=f' Bestätigung {count}/{cfg["confirmations"]}; daraus noch keine signalbedingte Änderung.'
        row.update(current=cur,target=min(target,cfg['max_stock']),signal=s['state'],reason=reason,count=count,basis=s['basis_date'],regime=s.get('regime','unknown'),detail=s)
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
        r['constraints']=[]
        delta=r['target']-r['current']
        buy_step=cfg['step']*.5 if r['regime']=='recovery' else cfg['step']
        if delta>buy_step+1e-9 or delta < -cfg['step']-1e-9:r['constraints'].append('Schrittgröße begrenzt die Änderung.')
        delta=max(-cfg['step'],min(buy_step,delta))
        if 1e-9<abs(delta)<cfg['minimum']-1e-9:r['constraints'].append('Änderung unter der Mindeständerung von '+str(cfg['minimum'])+' Prozentpunkten.')
        if abs(delta)<cfg['minimum']-1e-9:delta=0.
        r['next']=r['current']+min(0.,delta)
        r['buy']=max(0.,delta)
    for group in groups:
        members=[r for r in clean if r['group_key']==group]
        headroom=max(0.,cfg['max_group']-sum(r['next'] for r in members))
        desired=sum(r['buy'] for r in members)
        if desired>headroom:
            for r in members:
                if r['buy']>0:r['constraints'].append('Gruppengrenze begrenzt die verfügbare Aufstockung.')
                r['buy']*=headroom/desired
    available=min(100.-sum(r['next'] for r in clean),max(0.,cfg['max_equity']-sum(r['next'] for r in clean)))
    buys=sum(r['buy'] for r in clean)
    if buys>available:
        for r in clean:
            if r['buy']>0:r['constraints'].append('Verfügbare Liquidität bzw. Aktienquote begrenzt die Aufstockung.')
            r['buy']*=max(0.,available)/buys
    for r in clean:
        if 1e-9<r['buy']<cfg['minimum']-1e-9:r['constraints'].append('Verbleibende Aufstockung nach Verteilung unter der Mindeständerung.')
        if r['buy']<cfg['minimum']-1e-9:r['buy']=0.
        r['next']+=r['buy']
    budget=cfg['turnover']
    ordered=sorted(clean,key=lambda r:(r['next']>=r['current'],-abs(r['next']-r['current']),r['Ticker']))
    for r in ordered:
        delta=r['next']-r['current'];take=min(abs(delta),budget)
        if take<cfg['minimum']-1e-9:take=0.
        if take<abs(delta)-1e-9:
            r['reason']+=' Umsetzung durch Gesamtvolumengrenze begrenzt.'
            r['constraints'].append('Gesamtvolumengrenze begrenzt die Umsetzung; gegebenenfalls bleibt weniger als die Mindeständerung.')
        r['next']=r['current']+(take if delta>0 else -take)
        budget-=take
    output=[]
    for r in clean:
        delta=r['next']-r['current']
        if delta< -1e-9:action='Reduktion vorgeschlagen'
        elif delta>1e-9:action='Begrenzte Wiederaufstockung' if r['regime']=='recovery' else 'Aufstockung vorgeschlagen'
        elif r['signal'] in {'increase','reduce'} and r['count']<cfg['confirmations']:action='Bestätigung abwarten'
        elif r['signal']=='increase':action='Vorerst keine Aufstockung'
        elif r['signal']=='unknown':action='Daten prüfen'
        else:action='Gewicht beibehalten'
        cap_reason=any(s in r['reason'] for s in ['Einzelwertgrenze','Gruppengrenze','Aktienquote'])
        reason_kind='Risikogrenze' if delta< -1e-9 and cap_reason else 'Entwicklungssignal' if abs(delta)>1e-9 else 'Keine Änderung'
        d=r['detail']
        output.append({'Ticker':r['Ticker'],'Gruppe':r['Gruppe'],'Entwicklung':LABELS[r['regime']],
            'Ist %':r['current'],'Regelziel %':r['target'],'Vorschlag %':r['next'],'Änderung pp':delta,
            'Betrag Basiswährung':delta/100*total,'Signal':r['signal'],'Nächster Schritt':action,'Änderungsgrund':reason_kind,
            'Bestätigte Stände':r['count'],'Bestätigung':str(r['count'])+'/'+str(cfg['confirmations']) if r['signal'] in {'increase','reduce'} else '–','Tagesbasis':r['basis'],'Begründung':r['reason'],
            'Kursentwicklung 5T %':d.get('ret5'),'Kursentwicklung 20T %':d.get('ret20'),
            'Pie-Rang %':d.get('rank'),'Verglichene Titel':d.get('peer_count',0),
            'Umsetzungsgrenzen':' '.join(r['constraints']),
            'Gemeinsames Vergleichsfenster':d.get('peer_window',''),'Vergleichshinweis':d.get('peer_note','')})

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
    warnings=['Neue Pie-Regeln v30.21dj: frühere Bestätigungen werden nicht übernommen; gespeicherte Bestände und Regeln bleiben erhalten.'] if any(v.get('signal_policy')!=SIGNAL_POLICY for entries in (history or {}).values() for v in entries.values()) else []
    if any(not s['fresh'] for s in signals.values()):warnings.append('Mindestens ein Pie-Wert fehlt im frischen Scan. Unbekannte Signale erzeugen keine Käufe; Risikogrenzen können dennoch Reduktionsbedarf zeigen.')
    if any(r['next']>cfg['max_stock']+1e-8 for r in clean):warnings.append('Einzelwertgrenze im nächsten Schritt noch überschritten; Regelziel benötigt weitere Schritte oder gesonderte Risikoprüfung.')
    if any(sum(r['next'] for r in clean if r['group_key']==g)>cfg['max_group']+1e-8 for g in groups):warnings.append('Gruppengrenze im nächsten Schritt noch überschritten; keine zusätzlichen Käufe in dieser Gruppe.')
    if sum(r['next'] for r in clean)>cfg['max_equity']+1e-8:warnings.append('Aktienquote im nächsten Schritt noch über dem Limit; keine zusätzliche Aktienaufstockung.')
    return dict(policy=POLICY,signal_policy=SIGNAL_POLICY,currency=currency,total=total,rows=output,signals=signals,history=hist,rules=cfg,warnings=warnings,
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
