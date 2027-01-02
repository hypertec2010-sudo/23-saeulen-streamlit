"""Calendar status from existing scan evidence. No price or symbol lookups."""
from collections import Counter, defaultdict
from datetime import date
import pandas as pd
from . import chart_markets as cm
from .market_calendar import notice, MUHURAT, CLOSED, NOTICE_DAYS


def _market(symbol):
    try:
        return cm.market_for(symbol)
    except ValueError:
        return None


def render_notices(st, entries, now):
    selected={_market(t) for t in entries} - {None}
    local=pd.Timestamp(now).tz_convert('Europe/Berlin').date()
    if 0 <= (date(2027,12,31)-local).days <= NOTICE_DAYS:
        names=[cm.metadata(m)['market_name'] for m in sorted(set(CLOSED)-selected)]
        if names:
            st.warning('Kalenderupdate bis 31.12.2027 erforderlich · '+', '.join(names))
    for market in sorted(selected):
        day=pd.Timestamp(now).tz_convert(cm.metadata(market)['timezone']).date()
        message=notice(market,day)
        if message:
            st.warning(cm.metadata(market)['market_name']+' · '+message)
        if market=='XBOM' and day.year==2027 and day<=MUHURAT:
            st.caption('BSE · Sonderhandel am 29.10.2027, Uhrzeit offen. Tagesbasis frühestens am 30.10. um 00:30 Uhr Ortszeit verfügbar.')


def dates_by_market(payload,now):
    only=payload.get('provider_strategy')=='whole-universe-patterns'
    items=payload.get('rows' if only else 'preselection') or []
    groups=defaultdict(dict)
    for r in list(items)+list(payload.get('light_errors') or []):
        t=r.get('ticker')
        if not t:continue
        e=r.get('chart_patterns') or {}
        basis=e.get('basis_date') or r.get('signal_day')
        try:
            basis=date.fromisoformat(basis).isoformat()
        except (ValueError,TypeError):
            basis='ohne Datum'
        groups[_market(t)].setdefault(t,basis)
    for market,values in groups.items():
        name=cm.metadata(market)['market_name'] if market else 'Nicht unterstützt'
        try:
            expected=cm.completed_day(now,market).isoformat() if market else None
        except ValueError:
            expected=None
        counts=Counter(values.values())
        yield dict(name=name,expected=expected,dates=counts,total=len(values),
                   mismatches=[(t,d) for t,d in values.items() if d!=expected])


def render_dates(st,payload,now):
    rows=list(dates_by_market(payload,now))
    if not rows:return
    for row in rows:
        day=row['expected']
        counts=row['dates']
        actual=', '.join(f'{d} ({n})' for d,n in counts.most_common(3))
        if len(counts)>3:actual+=' …'
        match=f"{counts[day]}/{row['total']} passend" if day else 'Kalender nicht prüfbar'
        st.caption(f"{row['name']} · erwartet {day or '–'} · im Scan {actual} · {match}")
    if any(r['mismatches'] for r in rows):
        with st.expander('Abweichende Handelstage und fehlende Kursreihen'):
            st.caption('Je Aktie zählt die letzte verwendete Tageskerze im Vorscan. Der erwartete Tag folgt dem Börsenkalender mit 30 Minuten Puffer. Ein passendes Datum allein bestätigt keine vollständigen Kursdaten.')
            for row in rows:
                for t,d in row['mismatches']:
                    st.text(f"{t} · {d} · erwartet {row['expected'] or 'unbekannt'}")
