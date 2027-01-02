"""Shared local session schedules for daily analysis, intraday guards and outcomes."""
from datetime import date
from functools import lru_cache
import pandas as pd

CALENDAR_VERSION = '4.13.3'
ALIASES = {'US':'XNYS','XETRA':'XETR'}
# Additional published sessions beyond the installed library's holiday horizon.
# SSE announcement 2026-12-23, 10841920. SGX 2027 holiday list 2026-12-22
# and tradinghours.com/markets/sgx. Indian equities circular CMTR78111
# and BSE calendar (Economic Times 137193203).
CLOSED = {
    'XSES':'01-01 02-08 03-10 03-26 05-17 05-20 08-09 10-28',
    'XBOM':'01-26 03-10 03-22 03-26 04-14 04-15 04-19 05-17 06-16',
    'XSHG':'01-01 02-05 02-08 02-09 02-10 02-11 02-12 04-05 05-03 05-04 05-05 06-09 09-15 10-01 10-04 10-05 10-06 10-07',
}
MUHURAT = date(2027,10,29)
NOTICE_DAYS = 90


class DailySchedule:
    def __init__(self,schedule):
        self.schedule = schedule
        self.sessions = schedule.index

    def is_session(self,day):
        return pd.Timestamp(day) in self.sessions

    def session_close(self,day):
        return self.schedule.at[pd.Timestamp(day),'close']


def _extended(code, year, base):
    # Never modify exchange_calendars' shared cache. Only this local schedule
    # supplies the daily close, not an intraday trading window for these markets.
    schedule = base.schedule.copy()
    if year == 2027:
        dates = pd.bdate_range('2027-01-01','2027-12-31')
        dates = dates[~dates.strftime('%m-%d').isin(CLOSED[code].split())]
        regular = schedule.loc[pd.Timestamp('2026-12-29')]
        extra = pd.DataFrame(index=dates)
        for col, value in regular.items():
            if pd.isna(value):
                extra[col] = pd.Series(pd.NaT,index=dates,dtype=schedule[col].dtype)
            else:
                extra[col] = (dates.tz_localize('UTC') + (value-value.normalize())).astype(schedule[col].dtype)
        schedule = pd.concat([schedule,extra])
    if code == 'XSES':
        for d in ['2026-12-24','2026-12-31','2027-02-05','2027-12-24','2027-12-31']:
            if pd.Timestamp(d) in schedule.index:
                schedule.loc[d,'close'] = pd.Timestamp(d+' 12:00',tz='Asia/Singapore').tz_convert('UTC')
    if code == 'XBOM':
        # BSE special sessions, including two Sunday bars in 2026.
        for d,o,c in [('2024-11-01','18:00','19:00'),('2025-10-21','13:45','14:45'),('2026-02-01','09:15','15:30'),
                      ('2026-11-08','14:20','15:30')]:
            if schedule.index.min() <= pd.Timestamp(d) <= schedule.index.max():
                schedule.loc[pd.Timestamp(d),['open','close']] = [
                    pd.Timestamp(d+' '+time,tz='Asia/Kolkata').tz_convert('UTC') for time in (o,c)]
        if year == 2027:
            # Unknown special-session hours. No invented opening time. Use
            # local midnight as a conservative data cutoff, plus normal buffer.
            stamp = pd.Timestamp(MUHURAT)
            schedule.loc[stamp,'open'] = pd.NaT
            schedule.loc[stamp,'close'] = pd.Timestamp('2027-10-30',tz='Asia/Kolkata').tz_convert('UTC')
        schedule = schedule.sort_index()
    return DailySchedule(schedule)


@lru_cache(maxsize=96)
def calendar(market,year):
    code = ALIASES.get(market,market)
    if code in CLOSED and year>2027:
        raise ValueError(f'{code} · Kalender nur bis Ende 2027 vorhanden. Kalenderupdate erforderlich.')
    try:
        import exchange_calendars as xcals
    except ImportError as exc:
        raise ValueError('Für diese Börse fehlt exchange-calendars. Abhängigkeiten aus requirements.txt installieren.') from exc
    if xcals.__version__ != CALENDAR_VERSION:
        raise ValueError('Börsenkalender-Version passt nicht. requirements.txt installieren (exchange-calendars '+CALENDAR_VERSION+').')
    try:
        last = min(year,2026) if code in CLOSED else year
        args = dict(start=f'{year-3}-01-01',end=f'{last}-12-31')
        if code=='XNYS':
            from exchange_calendars.exchange_calendar_xnys import XNYSExchangeCalendar
            base = XNYSExchangeCalendar(**args)
        else:
            base = xcals.get_calendar(code,**args)
        if code in CLOSED and year>=2024:
            return _extended(code,year,base)
        return base
    except Exception as exc:
        raise ValueError(f'Verifizierter Börsenkalender für {code} / {year} nicht verfügbar. Tagesprüfung gesperrt.') from exc


def bounds(day,market):
    stamp = pd.Timestamp(day)
    schedule = calendar(market,stamp.year).schedule
    if stamp not in schedule.index:
        return None
    row = schedule.loc[stamp]
    return row['open'],row['close']


def notice(market,local_day):
    code=ALIASES.get(market,market)
    year=local_day.year
    try:
        calendar(code,year)
    except ValueError as exc:
        return str(exc)
    if (date(year,12,31)-local_day).days <= NOTICE_DAYS:
        try:
            calendar(code,year+1)
        except ValueError:
            return f'{code} · Kalender für {year+1} fehlt. Bitte bis 31.12.{year} aktualisieren.'
    return ''
