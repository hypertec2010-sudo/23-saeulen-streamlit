"""Dated Pie valuation from quantities and saved native quotes; no network calls.

Display currency is deliberately ignored: Yahoo GBp / GBX quotes are pence,
while GBP is pounds. A missing holding mark blocks the entire aggregate.
"""
import math
import re
import pandas as pd
from modules.trade_watch import number, utc, session_bounds
from modules.chart_markets import market_for, completed_day, calendar

POLICY = 'pie_quote_v30.21dd'
QUANTITY = 'Stückzahl'
BASES = ('EUR', 'USD', 'GBP', 'CHF')


def _date(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        raise ValueError('Datumsbeleg fehlt oder ist ungültig.')
    return pd.Timestamp(value).date()


def unit(raw):
    raw = str(raw or '').strip()
    if raw in {'GBp', 'GBX'}:
        return 'GBP', .01
    if re.fullmatch(r'[A-Z]{3}', raw):
        return raw, 1.
    raise ValueError('Native Kurswährung/Kurseinheit fehlt oder wird nicht unterstützt.')


def native_unit(result):
    from modules.quote_metadata import KEY
    from modules.ticker_resolver import resolve_ticker
    r=result or {};info=r.get('info') or {};frame=r.get('df')
    chart=frame.attrs.get(KEY) if isinstance(frame,pd.DataFrame) else None
    raw_info=str(info.get('currency') or '').strip()
    raw_chart=''
    if isinstance(chart,dict):
        expected=resolve_ticker(r.get('ticker') or r.get('Ticker')).provider_symbol
        if chart.get('symbol')!=expected:raise ValueError('Native Chartwährung gehört zu einem anderen Ticker.')
        raw_chart=str(chart.get('currency') or '').strip()
    if raw_info and raw_chart and unit(raw_info)!=unit(raw_chart):
        raise ValueError('Widersprüchliche native Einheiten in Info- und Chartantwort.')
    raw=raw_chart or raw_info
    currency,scale=unit(raw)
    return raw,currency,scale,('Yahoo-Chartantwort' if raw_chart else 'Yahoo-Infoantwort')


def build_quote(result, patterns=None, *, now=None):
    """Native closed mark independent of pattern detection and OHLC quality.

    Old callers may pass a pattern package, but only raw analysis history may
    establish a new mark. The compatibility path is used when no df exists.
    """
    from modules.chart_patterns import POLICY as CHART_POLICY
    from modules.chart_markets import daily_frame, metadata as market_metadata
    r = result or {}; p = patterns or {}
    ticker = str(r.get('ticker') or r.get('Ticker') or '').strip().upper()
    out = dict(policy=POLICY, ticker=ticker, available=False)
    try:
        raw,currency,scale,unit_source=native_unit(r)
        source = r.get('df')
        if isinstance(source, pd.DataFrame):
            market = market_for(ticker); current = utc(now)
            expected = completed_day(current, market)
            frame = daily_frame(source, market)
            if (not isinstance(frame.index,pd.DatetimeIndex) or frame.index.hasnans
                    or isinstance(frame.columns,pd.MultiIndex) or 'Close' not in frame
                    or not frame.index.is_monotonic_increasing):
                raise ValueError('Geordnete tägliche Schlusskurse fehlen.')
            dates=list(frame.index.date)
            if len(set(dates))!=len(dates):
                raise ValueError('Mehrere Kurszeilen je Datum; Tageskurs nicht eindeutig.')
            if any(d>current.tz_convert(market_metadata(market)['timezone']).date() for d in dates):
                raise ValueError('Historie enthält zukünftige Tageskurse.')
            closed=frame.loc[[d<=expected for d in dates]]
            if closed.empty:raise ValueError('Kein abgeschlossener Tageskurs vorhanden.')
            day=closed.index[-1].date()
            if day!=expected:raise ValueError('Letzter abgeschlossener Tageskurs veraltet: '+day.isoformat())
            price=number(closed['Close'].iloc[-1])
        else:
            # Preserve the contract for prior callers with an explicit closed
            # chart package; never infer units from its display currency.
            if p.get('policy')!=CHART_POLICY or p.get('ticker')!=ticker or not p.get('available') or p.get('stale'):
                raise ValueError('Native Tageshistorie fehlt; vorhandener Chartbeleg nicht verwendbar.')
            day=_date(p.get('basis_date'));bar=p['chart'][-1]
            if bar.get('date')!=day.isoformat():raise ValueError('Kurs und Tagesdatum passen nicht zusammen.')
            price=number(bar.get('close'))
        if price is None or price<=0:raise ValueError('Positiver Tagesschlusskurs fehlt.')
        attrs=(source.attrs.get('chsm_history') if isinstance(source,pd.DataFrame) else {}) or {}
        metadata=r.get('history_metadata') or {}
        fetched=str(metadata.get('fetched_at') or attrs.get('fetched_at') or '')
        return dict(out, available=True, price=price, raw_currency=raw,
                    currency=currency, unit_scale=scale, basis_date=day.isoformat(),
                    fetched_at=fetched, unit_source=unit_source, source='Gespeicherter Yahoo-Tagesschluss')
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return dict(out, reason=str(exc))


def clean_holdings(holdings):
    rows = holdings.to_dict('records') if isinstance(holdings, pd.DataFrame) else list(holdings or [])
    clean = []; seen = set()
    if not rows:
        raise ValueError('Mindestens eine Pie-Aktie auswählen.')
    for r in rows:
        ticker = str(r.get('Ticker') or '').strip().upper()
        quantity = number(r.get(QUANTITY)); group = str(r.get('Gruppe') or '').strip()
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9.\-]{0,23}', ticker) or ticker in seen:
            raise ValueError('Pie-Ticker fehlen oder sind doppelt.')
        if quantity is None or quantity < 0 or isinstance(r.get(QUANTITY), bool):
            raise ValueError(ticker + ': Stückzahl fehlt oder ist ungültig. Alte Istwerte werden nicht in Stückzahlen umgerechnet.')
        if not group or group.casefold() in {'nan', 'none', 'n/a', '-', 'unbekannt'}:
            raise ValueError(ticker + ': Risikogruppe/Sektor eintragen.')
        seen.add(ticker)
        clean.append(dict(Ticker=ticker, Gruppe=group, **{QUANTITY:quantity}))
    return clean


def _quotes(scan):
    rows = scan.to_dict('records') if isinstance(scan, pd.DataFrame) else list(scan or [])
    out = {}
    for r in rows:
        ticker = str(r.get('Ticker') or '').strip().upper()
        out[ticker] = dict(policy=POLICY,ticker=ticker,available=False,reason='Ticker mehrfach im Scan vorhanden; keine eindeutige Kurszuordnung.') if ticker in out else r.get('__pie_quote')
    return out


def _mark(ticker, quote, now):
    if not isinstance(quote, dict):
        raise ValueError('Pie-Kursfeld fehlt im Scan. Scanformat/Übernahme prüfen; kein belegter Kurs verfügbar.')
    if quote.get('policy') != POLICY:
        raise ValueError('Pie-Kursformat veraltet oder Update unvollständig.')
    if quote.get('ticker') != ticker:
        raise ValueError('Pie-Kursbeleg gehört zu einem anderen Ticker.')
    if not quote.get('available'):
        raise ValueError('Nativer Kursbeleg nicht verwendbar: '+str(quote.get('reason') or 'Grund im Scan nicht gespeichert.'))
    date = _date(quote.get('basis_date')); market = market_for(ticker)
    if date != completed_day(now, market):
        raise ValueError('Tageskurs veraltet oder noch nicht abgeschlossen; Scan aktualisieren.')
    currency, scale = unit(quote.get('raw_currency'))
    if quote.get('currency') != currency or number(quote.get('unit_scale')) != scale:
        raise ValueError('Kurseinheit ist widersprüchlich.')
    price = number(quote.get('price'))
    if price is None or price <= 0:
        raise ValueError('Positiver Kurs fehlt.')
    # A cached pre-close daily candle must not become final just by aging.
    try:
        fetched = utc(quote.get('fetched_at')) if quote.get('fetched_at') else None
        if fetched is None or fetched > now:
            raise ValueError('Verlässlicher Kurs-Abrufzeitpunkt fehlt.')
        if market in {'US', 'XETRA'}:
            bounds = session_bounds(date, market)
            if not bounds:raise ValueError('Handelsschluss nicht prüfbar.')
            close = bounds[1]
        else:
            close = calendar(market, date.year).schedule.loc[pd.Timestamp(date), 'close']
        if fetched < close + pd.Timedelta(minutes=30):
            raise ValueError('Kurs vor gesichertem Tagesabschluss abgerufen; neu analysieren.')
    except (KeyError, TypeError) as exc:
        raise ValueError('Kurs-Abrufzeitpunkt/Handelsschluss nicht prüfbar.') from exc
    return dict(currency=currency, scale=scale, price=price, date=date.isoformat(), fetched=fetched.isoformat())


def required_currencies(holdings, scan, *, currency='EUR', now=None):
    """Only valid positive holdings may trigger the single cached FX resolver."""
    current = utc(now); quotes = _quotes(scan); result = set()
    for r in clean_holdings(holdings):
        if r[QUANTITY] <= 0:continue
        try:
            mark = _mark(r['Ticker'], quotes.get(r['Ticker']), current)
            if mark['currency'] != currency:result.add(mark['currency'])
        except ValueError:
            continue
    return sorted(result)


def _fx_rate(source, base, fx, now):
    if source == base:return 1., 'Identisch', '–'
    if not isinstance(fx, dict) or fx.get('base_currency') != base:
        raise ValueError('Passender Wechselkurs zur Basiswährung fehlt.')
    date = _date(fx.get('reference_date'))
    age = (now.tz_convert('Europe/Berlin').date() - date).days
    if age < 0 or age > 7 or fx.get('reference_too_old') or fx.get('fallback_too_old'):
        raise ValueError('Wechselkursdatum ungültig oder älter als sieben Kalendertage.')
    if fx.get('mode') not in {'ecb', 'last_good'}:
        raise ValueError('Datierter ECB-Wechselkurs fehlt.')
    rate = number((fx.get('rates_to_base') or {}).get(source))
    if rate is None or rate <= 0:
        raise ValueError('Wechselkurs ' + source + '/' + base + ' fehlt.')
    label = 'ECB · gespeicherter Ersatzstand' if fx['mode'] == 'last_good' else 'ECB-Referenzkurs'
    return rate, label, date.isoformat()


def value(holdings, scan, *, currency='EUR', fx=None, now=None):
    current = utc(now)
    if currency not in BASES:raise ValueError('Basiswährung nicht unterstützt.')
    clean = clean_holdings(holdings); quotes = _quotes(scan)
    details = []; valued = []; errors = []
    for r in clean:
        ticker = r['Ticker']; quantity = r[QUANTITY]
        d = {**r, 'Rohkurs':None, 'Kurseinheit':'', 'Kursdatum':'', 'Kurs-Abruf':'', 'Einheit-Beleg':'',
             'FX zur Basis':None, 'FX-Datum':'', 'FX-Quelle':'', 'Istwert '+currency:None, 'Status':''}
        try:
            if quantity == 0:
                amount = 0.; d['Status'] = 'Kein Bestand; keine Kursbewertung nötig.'
            else:
                m = _mark(ticker, quotes.get(ticker), current)
                d.update({'Rohkurs':m['price'], 'Kurseinheit':quotes[ticker]['raw_currency'],
                          'Kursdatum':m['date'], 'Kurs-Abruf':m['fetched'], 'Einheit-Beleg':quotes[ticker].get('unit_source','')})
                rate, source, date = _fx_rate(m['currency'], currency, fx, current)
                amount = quantity * m['price'] * m['scale'] * rate
                if not math.isfinite(amount) or amount <= 0:
                    raise ValueError('Positionswert numerisch ungültig.')
                d.update({'FX zur Basis':rate, 'FX-Datum':date, 'FX-Quelle':source,
                          'Status':'Datierter Schätzwert; kein Live-Brokerwert.'})
            d['Istwert '+currency] = amount
            valued.append(dict(Ticker=ticker, Gruppe=r['Gruppe'], Istwert=amount))
        except ValueError as exc:
            d['Status'] = str(exc); errors.append(ticker + ': ' + str(exc))
        details.append(d)
    ok = not errors
    return dict(ok=ok, rows=details, errors=errors, holdings=valued if ok else [],
                total=sum(r['Istwert'] for r in valued) if ok else None, currency=currency)


def diagnose(holdings, scan):
    selected={r['Ticker'] for r in clean_holdings(holdings)}
    rows=scan.to_dict('records') if isinstance(scan,pd.DataFrame) else list(scan or [])
    report=[]
    for r in rows:
        ticker=str(r.get('Ticker') or '').strip().upper()
        if ticker not in selected:continue
        q=r.get('__pie_quote');p=r.get('__chart_patterns')
        report.append(dict(Ticker=ticker,pie_quote=q if isinstance(q,dict) else None,
            pie_field_type=type(q).__name__,chart_available=p.get('available') if isinstance(p,dict) else None,
            chart_reason=p.get('reason') if isinstance(p,dict) else None,
            quote_fetched=r.get('Kursdaten-Abruf'),quote_data_date=r.get('Kursdaten-Kerze')))
    present={r['Ticker'] for r in report}
    for ticker in sorted(selected-present):report.append(dict(Ticker=ticker,error='Ticker fehlt vollständig im aktuellen Scan.'))
    from modules import live_monitor
    from modules.version_info import APP_VERSION
    return dict(schema='pie_diagnosis_v30.21dg',app_version=APP_VERSION,
                monitor_capture=getattr(live_monitor,'PIE_QUOTE_CAPTURE_VERSION',None),rows=report)
