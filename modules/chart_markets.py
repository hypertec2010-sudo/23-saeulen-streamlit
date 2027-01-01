"""Daily chart markets only. Exchange suffixes never imply an intraday rollout.

Calendar source: exchange_calendars 4.13.3 (local rules, no network).
Yahoo suffix reference: https://help.yahoo.com/kb/account/SLN2310.html
US uses the existing calendar. Xetra uses the XETR schedule via session_bounds. Additional
markets require a verified calendar; there is no weekday-only fallback.
"""
from functools import lru_cache
import re
import pandas as pd
from modules.trade_watch import market_for as legacy_market_for
from modules.watch_setups import completed_day as legacy_completed_day

CALENDAR_VERSION='4.13.3'
# suffix: (calendar identifier, display name, exchange timezone)
MARKETS={
 'L':('XLON','Großbritannien · London','Europe/London'),
 'SW':('XSWX','Schweiz · SIX','Europe/Zurich'),
 'PA':('XPAR','Frankreich · Paris','Europe/Paris'),
 'AS':('XAMS','Niederlande · Amsterdam','Europe/Amsterdam'),
 'MI':('XMIL','Italien · Mailand','Europe/Rome'),
 'MC':('XMAD','Spanien · Madrid','Europe/Madrid'),
 'BR':('XBRU','Belgien · Brüssel','Europe/Brussels'),
 'LS':('XLIS','Portugal · Lissabon','Europe/Lisbon'),
 'VI':('XWBO','Österreich · Wien','Europe/Vienna'),
 'ST':('XSTO','Schweden · Stockholm','Europe/Stockholm'),
 'CO':('XCSE','Dänemark · Kopenhagen','Europe/Copenhagen'),
 'HE':('XHEL','Finnland · Helsinki','Europe/Helsinki'),
 'OL':('XOSL','Norwegen · Oslo','Europe/Oslo'),
 'WA':('XWAR','Polen · Warschau','Europe/Warsaw'),
 'TO':('XTSE','Kanada · Toronto','America/Toronto'),
 'V':('XTSX','Kanada · TSX Venture','America/Toronto'),
 'AX':('XASX','Australien · ASX','Australia/Sydney'),
 'NZ':('XNZE','Neuseeland · NZX','Pacific/Auckland'),
 'HK':('XHKG','Hongkong · HKEX','Asia/Hong_Kong'),
 'T':('XTKS','Japan · Tokio','Asia/Tokyo'),
 'SI':('XSES','Singapur · SGX','Asia/Singapore'),
 'KS':('XKRX','Südkorea · KRX','Asia/Seoul'),
 'TW':('XTAI','Taiwan · TWSE','Asia/Taipei'),
 'BO':('XBOM','Indien · BSE','Asia/Kolkata'),
 'SS':('XSHG','China · Shanghai','Asia/Shanghai'),
 'SA':('BVMF','Brasilien · B3','America/Sao_Paulo'),
 'MX':('XMEX','Mexiko · BMV','America/Mexico_City'),
}
LEGACY={'US':('XNYS','USA','America/New_York'),'XETRA':('XETR','Deutschland · Xetra','Europe/Berlin')}


def market_for(ticker):
    symbol=str(ticker or '').strip().upper()
    if '.' in symbol and symbol not in {'BRK.A','BRK.B'}:
        base, suffix=symbol.rsplit('.',1)
        if suffix in MARKETS and re.fullmatch(r'[A-Z0-9][A-Z0-9.\-]{0,19}',base):
            return MARKETS[suffix][0]
        if suffix!='DE':
            raise ValueError('Börsenplatz für Tagesmuster nicht unterstützt. Eindeutigen Yahoo-Ticker mit Börsenkürzel verwenden; keine automatische Umstellung der Notierung.')
    if symbol.endswith(('-USD','-EUR','-GBP','-BTC','-ETH')):
        raise ValueError('Diese Tagesmusterprüfung unterstützt Aktiennotierungen, keine Kryptowährungspaare.')
    return legacy_market_for(symbol)


def metadata(market):
    spec=LEGACY.get(market) or next((v for v in MARKETS.values() if v[0]==market),None)
    if spec is None:raise ValueError('Börsenplatz unbekannt.')
    return dict(market=market,market_name=spec[1],timezone=spec[2],calendar=spec[0],
                calendar_version='bestehende US-Regeln' if market == 'US' else 'exchange_calendars '+CALENDAR_VERSION)


@lru_cache(maxsize=96)
def calendar(market,year):
    # Some Asian calendars have a finite published holiday horizon. Request
    # only this year and the prior two years; never assume unknown future rules.
    try:
        import exchange_calendars as xcals
    except ImportError as exc:
        raise ValueError('Für Xetra und weitere Börsen fehlt exchange-calendars. Abhängigkeiten aus requirements.txt installieren.') from exc
    if xcals.__version__!=CALENDAR_VERSION:
        raise ValueError('Börsenkalender-Version passt nicht. requirements.txt installieren (exchange-calendars '+CALENDAR_VERSION+').')
    try:
        return xcals.get_calendar(market,start=f'{year-2}-01-01',end=f'{year}-12-31')
    except Exception as exc:
        raise ValueError('Verifizierter Börsenkalender für '+market+' / '+str(year)+' nicht verfügbar; Tagesmusterprüfung gesperrt.') from exc


def completed_day(now,market):
    if market in LEGACY:return legacy_completed_day(now,market)
    current=pd.Timestamp(now)
    if current.tzinfo is None:raise ValueError('Zeitpunkt ohne Zeitzone.')
    current=current.tz_convert('UTC')
    year=current.tz_convert(metadata(market)['timezone']).year
    cal=calendar(market,year)
    closed=cal.schedule.loc[cal.schedule['close']<=current-pd.Timedelta(minutes=30)]
    if closed.empty:raise ValueError('Vorherige abgeschlossene Börsensitzung fehlt.')
    return closed.index[-1].date()


def daily_frame(source,market):
    """Daily timestamps are interpreted in their own listing's local timezone."""
    if (market in LEGACY or not isinstance(source,pd.DataFrame)
            or not isinstance(source.index,pd.DatetimeIndex) or source.index.tz is None):
        return source
    out=source.copy()
    out.index=out.index.tz_convert(metadata(market)['timezone']).tz_localize(None)
    return out


def verified_sessions(dates,market,year):
    if market in LEGACY:return True
    cal=calendar(market,year)
    available={d.date() for d in cal.sessions}
    # The support map uses at most 520 daily bars; older source rows are not
    # checked here. A holiday bar inside that used window is not a valid candle.
    return all(d in available for d in dates)


def catalog_rows():
    return [{'Börsenkürzel':'.'+suffix,'Markt':spec[1],'Zeitzone':spec[2]}
            for suffix,spec in MARKETS.items()]


def continuous_sessions(dates,market,year):
    if market in LEGACY:return True
    cal=calendar(market,year)
    expected=[d.date() for d in cal.sessions if dates[0]<=d.date()<=dates[-1]]
    positions={d:i for i,d in enumerate(expected)}
    if not expected or any(d not in positions for d in dates):return False
    missing=len(expected)-len(dates)
    return missing/len(expected)<=.05 and all(positions[b]-positions[a]<=4 for a,b in zip(dates,dates[1:]))
