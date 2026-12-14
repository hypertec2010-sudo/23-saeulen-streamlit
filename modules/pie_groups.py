"""Pie risk groups from explicit saved groups or available scan sector metadata.

No network, ticker/name guessing, or automatic common 'unknown' risk bucket.
"""
import pandas as pd

EMPTY={'','-','—','nan','none','null','n/a','na','unbekannt','unknown','nicht verfügbar','nicht verfuegbar'}


def text(value):
    if value is None or pd.isna(value):return ''
    result=str(value).strip()
    return '' if result.casefold() in EMPTY else result


def sector(row):
    row=row or {}
    for key in ('__env_sector','Sektor','Sector','sector','sector_label'):
        value=text(row.get(key))
        if value:return value
    info=row.get('info')
    return text(info.get('sector')) if isinstance(info,dict) else ''


def resolve(prior=None,scan=None,explicit=None):
    return text(explicit) or text((prior or {}).get('Gruppe')) or sector(scan)


def fill_missing(holdings,group):
    group=text(group)
    if not group:raise ValueError('Gemeinsame Risikogruppe eintragen.')
    rows=holdings.to_dict('records') if isinstance(holdings,pd.DataFrame) else list(holdings)
    if not rows:raise ValueError('Mindestens eine Pie-Aktie auswählen.')
    return [dict(r,Gruppe=text(r.get('Gruppe')) or group) for r in rows]
