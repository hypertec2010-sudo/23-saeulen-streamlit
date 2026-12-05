"""Trading proximity of daily pattern evidence; no re-detection or provider calls."""
import pandas as pd
from modules.trade_watch import number

POLICY='pattern_relevance_v30.21db'
PROFILES={'Kurzfristig':dict(confirmed_age=3,forming_age=10,percent=2.,atr=1.),
          'Swing':dict(confirmed_age=10,forming_age=20,percent=5.,atr=2.)}


def _age(package,date):
    if not date:return None
    dates=[str(c.get('date','')) for c in package.get('chart',[]) if isinstance(c,dict)]
    date=str(date)
    if not dates or date not in dates:return None
    return sum(d>date for d in dates)


def _atr(package):
    value=number(package.get('atr'))
    if value is not None and value>0:return value
    chart=package.get('chart') or []
    if len(chart)<15:return None
    values=[]
    for i in range(len(chart)-14,len(chart)):
        h,l,prev=(number(chart[i].get('high')),number(chart[i].get('low')),number(chart[i-1].get('close')))
        if any(v is None or v<=0 for v in (h,l,prev)) or h<l:return None
        values.append(max(h-l,abs(h-prev),abs(l-prev)))
    return sum(values)/len(values)


def assess(package,pattern,profile='Kurzfristig'):
    p=package or {};record=pattern or {};rules=PROFILES.get(profile,PROFILES['Kurzfristig'])
    out=dict(policy=POLICY,profile=profile,eligible=False,state='unknown',label='Nicht einordbar',
             reason='Vollständigen Tagesbeleg laden.',age_bars=_age(p,record.get('confirmed_at') if record.get('phase')=='confirmed' else record.get('structure_known_at')),
             distance_pct=None,distance_atr=None,threshold=None)
    if not p.get('available') or record.get('phase') not in {'forming','confirmed'}:
        return {**out,'state':'inactive','label':'Kein aktiver Musterbeleg','reason':'Kein entstehendes oder bestätigtes Muster.'}
    if p.get('stale'):
        return {**out,'state':'stale','label':'Daten veraltet','reason':'Vor aktueller Einstiegsprüfung neu scannen.'}
    chart=p.get('chart') or [];close=number(chart[-1].get('close')) if chart else None
    line,pad,direction=(number(record.get('boundary_now')),number(record.get('confirmation_buffer')),record.get('direction'))
    if close is None or close<=0 or line is None or pad is None or pad<0 or direction not in {-1,1}:return out
    threshold=line+direction*pad
    if threshold<=0:return out
    signed=direction*(threshold-close)
    atr_value=_atr(p)
    out.update(threshold=threshold,distance_pct=signed/close*100,distance_atr=signed/atr_value if atr_value else None)
    target=number(record.get('projection'))
    if record.get('projection_touched') or (target is not None and direction*(target-close)<=0):
        return {**out,'state':'consumed','label':'Musterziel bereits erreicht','reason':'Keine noch offene Projektionsstrecke aus diesem Beleg.'}
    age=out['age_bars']
    if age is None:
        return {**out,'state':'unknown','label':'Alter nicht prüfbar','reason':'Belegdatum liegt nicht in der gespeicherten Tagesreihe.'}
    if record.get('break_before_known'):
        return {**out,'state':'late_evidence','label':'Bruch vor vollständigem Beleg','reason':'Der erste Bruch lag vor vollständiger Strukturkenntnis; kein rechtzeitiger Einstieg behauptet.'}
    if age>rules['confirmed_age' if record['phase']=='confirmed' else 'forming_age']:
        return {**out,'state':'old','label':'Älterer Beleg · Hintergrund','reason':f'{age} abgeschlossene Tageskerzen seit '+('Bestätigung.' if record['phase']=='confirmed' else 'Strukturbeleg.')}
    if out['distance_atr'] is None:
        return {**out,'state':'unknown','label':'Schwellenabstand nicht prüfbar','reason':'ATR aus abgeschlossenen Tageskerzen fehlt.'}
    percent,atr=abs(out['distance_pct']),abs(out['distance_atr'])
    near=percent<=rules['percent']+1e-9 and atr<=rules['atr']+1e-9
    if record['phase']=='forming':
        if signed<0:
            return {**out,'state':'pending','label':'Kurs jenseits · Bestätigung fehlt','reason':'Volumen- oder Strukturbeleg fehlt trotz Schwellenüberschreitung.'}
        if not near:
            return {**out,'state':'far','label':'Bestätigung noch weit entfernt','reason':f'Noch {percent:.1f} % / {atr:.2f} ATR zur Schwelle.'}
        return {**out,'eligible':True,'state':'near','label':'Nahe Bestätigung','reason':f'Noch {percent:.1f} % / {atr:.2f} ATR; abgeschlossenen Tagesbruch abwarten.'}
    if signed>0:
        return {**out,'state':'retest','label':'Zurück vor Bestätigungsschwelle','reason':'Aktueller Schluss hält die gepufferte Schwelle nicht mehr; frische Prüfung nötig.'}
    if not near:
        return {**out,'state':'extended','label':'Ausbruch bereits weit gelaufen','reason':f'{percent:.1f} % / {atr:.2f} ATR jenseits der aktuellen Schwelle.'}
    return {**out,'eligible':True,'state':'fresh','label':'Frisch bestätigt','reason':f'Bestätigung vor {age} abgeschlossenen Tageskerzen; Kurs noch nahe der Schwelle.'}


def sort_key(package,pattern,profile='Kurzfristig'):
    result=assess(package,pattern,profile)
    return (not result['eligible'],{'fresh':0,'near':1}.get(result['state'],2),
            abs(result['distance_atr']) if result['distance_atr'] is not None else float('inf'),
            result['age_bars'] if result['age_bars'] is not None else 999)
