"""Central market-data provider facade introduced in v28.4.5a.

Phase A intentionally keeps Yahoo/yfinance as the only active provider.  The
rest of the application calls this facade at the main history/info entry
points so retries, fallback providers and diagnostics can be added centrally
in later v28.4.5 releases without changing the trading logic again.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import importlib
import importlib.util
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import pandas as pd
import requests

from modules.ticker_resolver import resolve_ticker
from modules.provider_trace import traced, note


# Request-local refresh intent: never a global cache flush or a quarantine bypass.
_HISTORY_REFRESH_TOKEN = ContextVar("chsm_history_refresh_token", default="")


@contextmanager
def history_refresh_scope(token=""):
    marker = _HISTORY_REFRESH_TOKEN.set(str(token or ""))
    try:
        yield
    finally:
        _HISTORY_REFRESH_TOKEN.reset(marker)


class MarketDataError(RuntimeError):
    """Base exception for provider failures."""


class MarketDataRateLimitError(MarketDataError):
    """Raised when the upstream provider reports a rate limit."""


class ProviderCoolingDownError(MarketDataRateLimitError):
    """Raised while Yahoo is quarantined after a confirmed rate limit."""


@dataclass(frozen=True)
class ProviderStatus:
    provider: str
    symbol: str
    operation: str
    ok: bool
    message: str = ""
    timestamp: float = 0.0


@dataclass(frozen=True)
class ProviderHealth:
    provider: str
    symbol: str
    checked_at: float
    overall: str
    history_ok: Optional[bool]
    info_ok: Optional[bool]
    rate_limited: bool
    history_message: str = ""
    info_message: str = ""
    yfinance_version: str = ""
    curl_cffi_installed: bool = False
    curl_cffi_active: Optional[bool] = None
    http_backend: str = ""


@dataclass(frozen=True)
class ProviderQuarantine:
    active: bool
    until: float = 0.0
    remaining_seconds: int = 0
    reason: str = ""


def _safe_health_message(exc: BaseException) -> str:
    """Return a compact, non-sensitive provider-health message."""
    text = str(exc or "").replace("\n", " ").replace("\r", " ").strip()
    lowered = text.lower()
    if _looks_rate_limited(exc):
        return "Yahoo begrenzt die Abfragen voruebergehend (Rate-Limit)."
    if "timeout" in lowered or "timed out" in lowered:
        return "Provider-Abfrage hat das Zeitlimit ueberschritten."
    if "connection" in lowered or "network" in lowered:
        return "Provider-Verbindung konnte nicht hergestellt werden."
    if not text:
        return type(exc).__name__
    return f"{type(exc).__name__}: {text[:160]}"


def _looks_rate_limited(exc: BaseException) -> bool:
    text = str(exc or "").lower()
    needles = (
        "too many requests",
        "rate limit",
        "rate-limited",
        "ratelimit",
        "http 429",
        "status code 429",
        "response code = 429",
    )
    return any(token in text for token in needles)


class YahooProvider:
    """Thin, defensive wrapper around yfinance.

    No long sleeps or automatic retries are performed in v28.4.5a.  This is
    deliberate: the live scanner already has checkpointing and should not be
    blocked by hidden waits.  v28.4.5c will add the explicit retry queue.
    """

    name = "yahoo"

    def __init__(self):
        import yfinance as yf

        self._yf = yf

    def ticker(self, symbol: str):
        return self._yf.Ticker(str(symbol or "").strip())

    def history(self, symbol: str, **kwargs) -> pd.DataFrame:
        try:
            ticker = self.ticker(symbol)
            frame = ticker.history(**kwargs)
            from modules.quote_metadata import from_loaded_ticker
            return from_loaded_ticker(frame, ticker, symbol) if isinstance(frame, pd.DataFrame) else pd.DataFrame()
        except Exception as exc:
            if _looks_rate_limited(exc):
                raise MarketDataRateLimitError(str(exc)) from exc
            raise MarketDataError(str(exc)) from exc

    def download(self, symbol: str, **kwargs) -> pd.DataFrame:
        try:
            frame = self._yf.download(str(symbol or "").strip(), **kwargs)
            return frame if isinstance(frame, pd.DataFrame) else pd.DataFrame()
        except Exception as exc:
            if _looks_rate_limited(exc):
                raise MarketDataRateLimitError(str(exc)) from exc
            raise MarketDataError(str(exc)) from exc



def _period_start_epoch(period: str) -> int:
    now = datetime.now(timezone.utc)
    text = str(period or "3y").strip().lower()
    try:
        if text.endswith("d"):
            delta = timedelta(days=max(1, int(text[:-1])))
        elif text.endswith("mo"):
            delta = timedelta(days=max(1, int(text[:-2])) * 31)
        elif text.endswith("y"):
            delta = timedelta(days=max(1, int(text[:-1])) * 366)
        elif text == "max":
            return 0
        else:
            delta = timedelta(days=3 * 366)
    except Exception:
        delta = timedelta(days=3 * 366)
    return int((now - delta).timestamp())


def _raw_yahoo_chart_history(symbol: str, **kwargs) -> pd.DataFrame:
    """Direct Yahoo chart endpoint fallback.

    This is intentionally independent of yfinance's parsing/cache path. It is
    especially useful for very new/recycled symbols where ``Ticker.history``
    can temporarily return an empty frame even though Yahoo already exposes
    chart candles.
    """
    interval = str(kwargs.get("interval") or "1d")
    start = kwargs.get("start")
    end = kwargs.get("end")
    period = kwargs.get("period") or "3y"
    if start:
        try:
            period1 = int(pd.Timestamp(start, tz="UTC").timestamp())
        except Exception:
            period1 = _period_start_epoch(period)
    else:
        period1 = _period_start_epoch(period)
    if end:
        try:
            period2 = int(pd.Timestamp(end, tz="UTC").timestamp())
        except Exception:
            period2 = int(datetime.now(timezone.utc).timestamp()) + 86400
    else:
        period2 = int(datetime.now(timezone.utc).timestamp()) + 86400

    params = {
        "period1": period1,
        "period2": period2,
        "interval": interval,
        "events": "div,splits,capitalGains",
        "includeAdjustedClose": "true",
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124 Safari/537.36",
        "Accept": "application/json,text/plain,*/*",
    }
    last_exc = None
    for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{symbol}"
        try:
            note("raw_http",symbol=symbol,operation="chart_endpoint")
            response = requests.get(url, params=params, headers=headers, timeout=12)
            if response.status_code == 429:
                raise MarketDataRateLimitError("Yahoo chart endpoint HTTP 429")
            response.raise_for_status()
            payload = response.json() or {}
            chart = payload.get("chart") or {}
            err = chart.get("error")
            if err:
                raise MarketDataError(str(err))
            results = chart.get("result") or []
            if not results:
                continue
            result = results[0] or {}
            ts = result.get("timestamp") or []
            indicators = result.get("indicators") or {}
            quotes = indicators.get("quote") or []
            if not ts or not quotes:
                continue
            q = quotes[0] or {}
            adj_sets = indicators.get("adjclose") or []
            adj = (adj_sets[0] or {}).get("adjclose") if adj_sets else None
            idx = pd.to_datetime(ts, unit="s", utc=True)
            data = {
                "Open": q.get("open", []),
                "High": q.get("high", []),
                "Low": q.get("low", []),
                "Close": q.get("close", []),
                "Volume": q.get("volume", []),
            }
            frame = pd.DataFrame(data, index=idx)
            if bool(kwargs.get('auto_adjust',False)) and (not adj or len(adj)!=len(frame)):
                raise MarketDataError('Bereinigte Tagesdaten ohne vollständige Adjusted-Close-Reihe; keine unbereinigte Ersatzbasis.')
            if adj and len(adj) == len(frame):
                frame["Adj Close"] = adj
                if bool(kwargs.get("auto_adjust", False)):
                    raw_close = pd.to_numeric(frame["Close"], errors="coerce")
                    adj_close = pd.to_numeric(frame["Adj Close"], errors="coerce")
                    ratio = adj_close / raw_close.replace(0, pd.NA)
                    for col in ("Open", "High", "Low"):
                        frame[col] = pd.to_numeric(frame[col], errors="coerce") * ratio
                    frame["Close"] = adj_close
            frame = frame.dropna(subset=["Close"]).sort_index()
            from modules.quote_metadata import attach
            return attach(frame, result.get("meta"), symbol)
        except MarketDataRateLimitError:
            raise
        except Exception as exc:
            last_exc = exc
            continue
    if isinstance(last_exc, MarketDataRateLimitError):
        raise last_exc
    return pd.DataFrame()

class MarketDataProvider:
    """Single application facade for external market-data access."""

    def __init__(self, primary: Optional[YahooProvider] = None):
        self.primary = primary or YahooProvider()
        self._lock = threading.Lock()
        self._status: Dict[str, ProviderStatus] = {}
        # v28.4.5c: one shared throttle/cooldown for all Yahoo requests.
        # This avoids a large watchlist hammering Yahoo immediately after a 429.
        self._request_lock = threading.Lock()
        self._last_request_at = 0.0
        self._cooldown_until = 0.0
        self._min_request_gap = 0.75
        # v30.21r: a tiny cached health probe. It deliberately runs far less
        # often than normal app reruns so the diagnostic itself cannot create
        # provider pressure.
        self._health_lock = threading.Lock()
        self._health_cache: Optional[ProviderHealth] = None
        self._health_cache_ttl = 15 * 60.0
        # v30.21at: short in-process history cache. The Kandidaten-Radar first
        # performs a price-only light scan; finalists are then sent through the
        # full CHSM analysis. Keeping the exact same 3y history in memory avoids
        # fetching it a second time for those finalists. The cache is deliberately
        # short-lived and process-local so normal freshness semantics stay intact.
        self._history_cache_lock = threading.Lock()
        self._history_cache: Dict[Any, tuple[float, pd.DataFrame]] = {}
        self._history_cache_tokens = {}
        self._history_cache_ttl = 15 * 60.0
        self._history_cache_max_items = 600
        from modules.provider_supplements import SupplementalCache
        self._supplement_cache = SupplementalCache(self)
        # v30.21s: a confirmed Yahoo rate limit quarantines the provider for
        # 30 minutes. This is intentionally much longer than the old per-request
        # retry sleep and prevents Live-Screener, Radar and Sofortanalyse from
        # repeatedly probing a blocked Cloud IP.
        self._quarantine_until = 0.0
        self._quarantine_reason = ""
        self._quarantine_seconds = 30 * 60.0

    def quarantine_state(self) -> ProviderQuarantine:
        now = time.time()
        with self._request_lock:
            until = float(self._quarantine_until or 0.0)
            reason = str(self._quarantine_reason or "")
        remaining = max(0, int(round(until - now)))
        active = remaining > 0
        if not active and until:
            with self._request_lock:
                if self._quarantine_until and self._quarantine_until <= time.time():
                    self._quarantine_until = 0.0
                    self._quarantine_reason = ""
            until = 0.0
            reason = ""
        return ProviderQuarantine(active=active, until=until, remaining_seconds=remaining, reason=reason)

    def _set_quarantine(self, *, reason: str = "Yahoo Rate-Limit", seconds: Optional[float] = None) -> ProviderQuarantine:
        duration = self._quarantine_seconds if seconds is None else max(1.0, float(seconds))
        until = time.time() + duration
        with self._request_lock:
            self._quarantine_until = max(float(self._quarantine_until or 0.0), until)
            self._quarantine_reason = str(reason or "Yahoo Rate-Limit")[:200]
        return self.quarantine_state()

    def clear_quarantine(self) -> None:
        with self._request_lock:
            self._quarantine_until = 0.0
            self._quarantine_reason = ""
            self._cooldown_until = 0.0

    def ensure_available(self, *, allow_probe: bool = False) -> None:
        state = self.quarantine_state()
        if state.active and not allow_probe:
            note("blocked")
            minutes = max(1, int((state.remaining_seconds + 59) // 60))
            raise ProviderCoolingDownError(
                f"Yahoo Provider-Cooldown aktiv; noch ca. {minutes} Min. Keine neue Provider-Abfrage gestartet."
            )

    def _pace_request(self, *, allow_probe: bool = False, min_gap: Optional[float] = None) -> None:
        self.ensure_available(allow_probe=allow_probe)
        with self._request_lock:
            now = time.monotonic()
            cooldown_wait = 0.0 if allow_probe else (self._cooldown_until - now)
            effective_gap = self._min_request_gap if min_gap is None else max(self._min_request_gap, float(min_gap))
            wait_for = max(0.0, cooldown_wait, effective_gap - (now - self._last_request_at))
            if wait_for > 0:
                time.sleep(min(wait_for, 12.0))
            self._last_request_at = time.monotonic()
        note("request")

    def _note_rate_limit(self, attempt: int = 0) -> None:
        # Short exponential cooldown. The scanner retries only the affected ticker;
        # no full-watchlist restart is necessary.
        cooldown = (2.0, 5.0, 10.0)[min(max(int(attempt), 0), 2)]
        with self._request_lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + cooldown)

    def is_rate_limit_error(self, exc: BaseException) -> bool:
        return isinstance(exc, MarketDataRateLimitError) or _looks_rate_limited(exc)

    def mark_rate_limited(self, symbol: str = "AAPL", *, source: str = "Yahoo") -> ProviderHealth:
        """Publish a rate-limit observation from any app path into health state."""
        clean = self.normalize_symbol(symbol) or "AAPL"
        yf_version, curl_installed, curl_active, backend = self._http_backend_health()
        result = ProviderHealth(
            provider=self.primary.name,
            symbol=clean,
            checked_at=time.time(),
            overall="rate_limited",
            history_ok=False,
            info_ok=None,
            rate_limited=True,
            history_message=f"{source}: Yahoo begrenzt die Abfragen voruebergehend (Rate-Limit).",
            info_message="Wegen aktivem Rate-Limit nicht zusaetzlich getestet.",
            yfinance_version=yf_version,
            curl_cffi_installed=bool(curl_installed),
            curl_cffi_active=curl_active,
            http_backend=backend,
        )
        with self._health_lock:
            self._health_cache = result
        self._note_rate_limit(2)
        note("rate_limited",symbol=symbol)
        self._set_quarantine(reason=f"{source}: Yahoo Rate-Limit")
        return result

    def _http_backend_health(self) -> tuple[str, bool, Optional[bool], str]:
        """Return yfinance/curl_cffi backend metadata without network access."""
        yf_obj = getattr(self.primary, "_yf", None)
        yf_version = str(getattr(yf_obj, "__version__", "") or "")
        try:
            curl_installed = importlib.util.find_spec("curl_cffi") is not None
        except Exception:
            curl_installed = False

        backend = ""
        curl_active: Optional[bool] = None
        try:
            yf_data = importlib.import_module("yfinance.data")
            requests_obj = getattr(yf_data, "requests", None)
            module_name = str(getattr(requests_obj, "__name__", "") or "")
            if module_name:
                backend = module_name
                curl_active = "curl_cffi" in module_name.lower()
        except Exception:
            pass

        if not backend:
            try:
                yf_data = importlib.import_module("yfinance.data")
                data_cls = getattr(yf_data, "YfData", None)
                data_obj = data_cls() if data_cls is not None else None
                session = getattr(data_obj, "_session", None)
                if session is not None:
                    backend = f"{type(session).__module__}.{type(session).__name__}"
                    curl_active = "curl_cffi" in backend.lower()
            except Exception:
                pass

        if curl_active is None and not curl_installed:
            curl_active = False
        return yf_version, curl_installed, curl_active, backend

    def health_check(self, *, force: bool = False, symbol: str = "AAPL") -> ProviderHealth:
        """Run a low-cost Yahoo/yfinance health probe with a 15-minute cache.

        The probe intentionally performs at most one lightweight history call
        and, only when history succeeds, one fast-info lookup. It never enters
        the normal multi-retry/fallback history path.
        """
        now = time.time()
        quarantine = self.quarantine_state()
        with self._health_lock:
            cached = self._health_cache
            if quarantine.active and not force:
                if cached is not None:
                    return cached
                clean_q = self.normalize_symbol(symbol) or "AAPL"
                yf_version, curl_installed, curl_active, backend = self._http_backend_health()
                return ProviderHealth(
                    provider=self.primary.name, symbol=clean_q, checked_at=now, overall="rate_limited",
                    history_ok=False, info_ok=None, rate_limited=True,
                    history_message="Yahoo Provider-Cooldown aktiv; keine neue Kursabfrage gestartet.",
                    info_message="Wegen aktivem Provider-Cooldown nicht getestet.",
                    yfinance_version=yf_version, curl_cffi_installed=bool(curl_installed),
                    curl_cffi_active=curl_active, http_backend=backend,
                )
            if (
                not force
                and cached is not None
                and (now - float(cached.checked_at or 0.0)) < self._health_cache_ttl
            ):
                return cached

            clean = self.normalize_symbol(symbol) or "AAPL"
            resolved = self.resolve_symbol(clean) or clean
            yf_version, curl_installed, curl_active, backend = self._http_backend_health()

            history_ok: Optional[bool] = None
            info_ok: Optional[bool] = None
            history_message = ""
            info_message = ""
            rate_limited = False

            try:
                self._pace_request(allow_probe=bool(force))
                frame = self.primary.history(
                    resolved,
                    period="5d",
                    interval="1d",
                    auto_adjust=False,
                    actions=False,
                )
                history_ok = isinstance(frame, pd.DataFrame) and not frame.empty
                history_message = (
                    f"{len(frame)} Tageszeilen empfangen."
                    if history_ok
                    else "Yahoo lieferte keine Kurszeilen."
                )
            except Exception as exc:
                history_ok = False
                rate_limited = self.is_rate_limit_error(exc)
                history_message = _safe_health_message(exc)
                if rate_limited:
                    self._note_rate_limit(2)

            # Do not create an additional Yahoo request while an active rate
            # limit is already established by the history probe.
            if rate_limited:
                info_ok = None
                info_message = "Wegen aktivem Rate-Limit nicht zusaetzlich getestet."
            elif history_ok:
                try:
                    ticker = self.primary.ticker(resolved)
                    self._pace_request(allow_probe=bool(force))
                    fast = getattr(ticker, "fast_info", None)
                    last_price = None
                    if fast is not None:
                        try:
                            last_price = fast.get("last_price")
                        except Exception:
                            try:
                                last_price = fast["last_price"]
                            except Exception:
                                last_price = None
                    info_ok = last_price is not None
                    info_message = (
                        "Fast-Info erreichbar."
                        if info_ok
                        else "Fast-Info lieferte keinen letzten Kurs."
                    )
                except Exception as exc:
                    info_ok = False
                    rate_limited = rate_limited or self.is_rate_limit_error(exc)
                    info_message = _safe_health_message(exc)
                    if self.is_rate_limit_error(exc):
                        self._note_rate_limit(2)
            else:
                info_ok = None
                info_message = "Nicht getestet, weil der Kursdaten-Test bereits fehlgeschlagen ist."

            if rate_limited:
                overall = "rate_limited"
                self._set_quarantine(reason="Provider-Health: Yahoo Rate-Limit")
            elif history_ok and info_ok:
                overall = "ok"
            elif history_ok:
                overall = "partial"
            else:
                overall = "down"

            result = ProviderHealth(
                provider=self.primary.name,
                symbol=clean,
                checked_at=now,
                overall=overall,
                history_ok=history_ok,
                info_ok=info_ok,
                rate_limited=bool(rate_limited),
                history_message=history_message,
                info_message=info_message,
                yfinance_version=yf_version,
                curl_cffi_installed=bool(curl_installed),
                curl_cffi_active=curl_active,
                http_backend=backend,
            )
            self._health_cache = result
            if force and overall in {"ok", "partial"} and history_ok:
                self.clear_quarantine()
            return result

    @staticmethod
    def normalize_symbol(symbol: str) -> str:
        return str(symbol or "").strip().upper()

    @staticmethod
    def validate_symbol(symbol: str) -> str:
        clean=MarketDataProvider.normalize_symbol(symbol)
        # Two observed runs: bare SMSN returned no history, then the raw chart
        # route reported 429. The intended exchange is explicitly unresolved.
        # Keep the watchlist entry; require an explicit qualified listing.
        if clean == "SMSN":
            raise MarketDataError("SMSN: Börsenplatz klären. Für diesen ungeklärten Eintrag wird keine Yahoo-Abfrage gestartet. Bitte gewünschten Börsenticker bzw. ISIN prüfen.")
        return clean

    @staticmethod
    def resolve_symbol(symbol: str) -> str:
        return resolve_ticker(symbol).provider_symbol

    @staticmethod
    def resolve(symbol: str):
        return resolve_ticker(symbol)

    def _record(self, symbol: str, operation: str, ok: bool, message: str = "") -> None:
        key = f"{self.normalize_symbol(symbol)}::{operation}"
        status = ProviderStatus(
            provider=self.primary.name,
            symbol=self.normalize_symbol(symbol),
            operation=operation,
            ok=bool(ok),
            message=str(message or "")[:400],
            timestamp=time.time(),
        )
        with self._lock:
            self._status[key] = status

    def last_status(self, symbol: str, operation: str = "history") -> Optional[ProviderStatus]:
        key = f"{self.normalize_symbol(symbol)}::{operation}"
        with self._lock:
            return self._status.get(key)

    def get_ticker(self, symbol: str):
        self.ensure_available()
        clean = self.validate_symbol(symbol)
        resolved = self.resolve_symbol(clean)
        if not resolved:
            raise MarketDataError("Ticker fehlt.")
        try:
            obj = self.primary.ticker(resolved)
            self._record(clean, "ticker", True)
            return obj
        except Exception as exc:
            self._record(clean, "ticker", False, str(exc))
            if _looks_rate_limited(exc):
                raise MarketDataRateLimitError(str(exc)) from exc
            raise MarketDataError(str(exc)) from exc

    @staticmethod
    def _clean_history_frame(frame: Any) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            return pd.DataFrame()
        out = frame.copy()
        try:
            if hasattr(out.columns, "nlevels") and out.columns.nlevels > 1:
                out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]
        except Exception:
            pass
        try:
            out = out[~out.index.duplicated(keep="last")].sort_index()
        except Exception:
            pass
        return out

    @staticmethod
    def _history_cache_key(resolved: str, request_kwargs: Dict[str, Any]) -> tuple:
        items = []
        for key, value in sorted((request_kwargs or {}).items(), key=lambda kv: str(kv[0])):
            try:
                token = value.isoformat() if hasattr(value, "isoformat") else repr(value)
            except Exception:
                token = str(value)
            items.append((str(key), token))
        return (str(resolved or "").upper(), tuple(items))

    def _history_cache_get(self, resolved: str, request_kwargs: Dict[str, Any]) -> Optional[pd.DataFrame]:
        key = self._history_cache_key(resolved, request_kwargs)
        now = time.time()
        with self._history_cache_lock:
            hit = self._history_cache.get(key)
            if not hit:
                return None
            stamp, frame = hit
            if now - float(stamp) > self._history_cache_ttl:
                self._history_cache.pop(key, None)
                self._history_cache_tokens.pop(key, None)
                return None
            token = _HISTORY_REFRESH_TOKEN.get()
            if token and self._history_cache_tokens.get(key) != token:
                return None
            return self._annotate_history(frame, from_cache=True)

    def _history_cache_put(self, resolved: str, request_kwargs: Dict[str, Any], frame: pd.DataFrame) -> None:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            return
        key = self._history_cache_key(resolved, request_kwargs)
        now = time.time()
        with self._history_cache_lock:
            self._history_cache[key] = (now, frame.copy())
            self._history_cache_tokens[key] = _HISTORY_REFRESH_TOKEN.get()
            if len(self._history_cache) > self._history_cache_max_items:
                oldest = sorted(self._history_cache.items(), key=lambda kv: kv[1][0])[: max(1, len(self._history_cache) - self._history_cache_max_items)]
                for old_key, _ in oldest:
                    self._history_cache.pop(old_key, None)
                    self._history_cache_tokens.pop(old_key, None)

    def _annotate_history(self, frame, *, from_cache):
        out = frame.copy()
        now = datetime.now(timezone.utc).isoformat()
        prior = dict(out.attrs.get("chsm_history") or {})
        date = ""
        if not out.empty:
            try:
                date = pd.Timestamp(out.index[-1]).date().isoformat()
            except Exception:
                pass
        out.attrs["chsm_history"] = {
            "fetched_at": prior.get("fetched_at", "") if from_cache else now,
            "served_at": now, "from_cache": bool(from_cache),
            "provider": str(getattr(self.primary, "name", "Yahoo")),
            "data_date": date, "fresh_requested": bool(_HISTORY_REFRESH_TOKEN.get()),
        }
        return out

    def _recover_empty_daily_tail(self, symbol, resolved, kwargs, frame):
        """One same-adjustment chart recovery per cached response, never fill.

        Long histories also need recovery when their last completed OHLC row
        is empty. Broad Light scans keep their one-request contract. Intraday,
        partial/infinite candles and unknown calendars are not repaired here.
        """
        required=['Open','High','Low','Close']
        if (str(kwargs.get('interval') or '1d').lower() not in {'1d','1day','day'}
                or 'auto_adjust' not in kwargs
                or frame.attrs.get('chsm_tail_recovery')
                or not isinstance(frame.index,pd.DatetimeIndex)
                or not all(k in frame for k in required)):
            return frame
        try:
            from modules.chart_markets import market_for,completed_day,daily_frame,metadata
            market=market_for(symbol)
            expected=completed_day(pd.Timestamp.now(tz='UTC'),market)
            today=pd.Timestamp.now(tz='UTC').tz_convert(metadata(market)['timezone']).date()
            local=daily_frame(frame,market)
            closed=local.loc[local.index.date<=expected,required]
            if closed.empty or not closed.iloc[-1].isna().all():return frame
            needed=closed.index[-1].date()
        except (ValueError,TypeError,KeyError):
            return frame
        out=frame.copy()
        out.attrs['chsm_tail_recovery']=dict(status='unresolved',missing_date=needed.isoformat(),
                                          auto_adjust=bool(kwargs.get('auto_adjust',False)))
        try:
            self.ensure_available()
            self._pace_request()
            raw=self._clean_history_frame(_raw_yahoo_chart_history(resolved,**kwargs))
            if raw.empty or not all(k in raw for k in required):return out
            candidate=daily_frame(raw,market)
            if (not candidate.index.is_monotonic_increasing or candidate.index.has_duplicates
                    or len(set(candidate.index.date))!=len(candidate)
                    or any(d>today for d in candidate.index.date)):
                return out
            candidate=candidate.loc[candidate.index.date<=expected,required].tail(520)
            if candidate.empty or candidate.index[-1].date()<needed:return out
            if len(candidate)<min(len(closed),520):return out
            original_dates={d for d in closed.tail(520).index.date if d>=candidate.index[0].date()}
            if not original_dates.issubset(set(candidate.index.date)):return out
            import math
            numeric=candidate.apply(pd.to_numeric,errors='coerce')
            valid=numeric.apply(lambda c:c.map(lambda v:pd.notna(v) and math.isfinite(v) and v>0)).all(axis=1)
            valid &= numeric.High>=numeric[['Open','Low','Close']].max(axis=1)
            valid &= numeric.Low<=numeric[['Open','High','Close']].min(axis=1)
            if not valid.all():return out
            # Adjustment comes from this independent, complete response using
            # exactly the caller's auto_adjust setting; never splice raw bars.
            raw.attrs['chsm_tail_recovery']={**out.attrs['chsm_tail_recovery'],
                                            'status':'recovered','source':'Yahoo chart same adjustment'}
            note('history_recovered',symbol=symbol,operation='empty_daily_tail')
            return raw
        except MarketDataRateLimitError:
            self.mark_rate_limited(symbol,source='Kursdaten-Schlusskerze')
            raise
        except Exception:
            return out

    @traced("history_light")
    def get_history_light(self, symbol: str, **kwargs) -> pd.DataFrame:
        """One-request history path for broad discovery scans.

        Unlike ``get_history`` this deliberately skips the young-listing/raw-chart/
        max-history recovery chain. A discovery prefilter should never spend three
        or four Yahoo calls proving one weak/invalid symbol. Successful frames are
        written into the same 15-minute history cache used by the full analysis.
        """
        self.ensure_available()
        clean = self.validate_symbol(symbol)
        resolution = self.resolve(clean)
        resolved = resolution.provider_symbol
        if not resolved:
            return pd.DataFrame()
        request_kwargs = dict(kwargs)
        if resolution.history_start and not request_kwargs.get("interval"):
            request_kwargs.pop("period", None)
            request_kwargs["start"] = resolution.history_start
        cached = self._history_cache_get(resolved, request_kwargs)
        if cached is not None:
            note("cache",symbol=clean,operation="history_light")
            self._record(clean, "history_light", True, f"cache; provider_symbol={resolved}; rows={len(cached)}")
            return cached
        try:
            # Broad Radar-Light scans are deliberately slower than normal
            # single-stock calls to avoid a 100-symbol burst against Yahoo.
            self._pace_request(min_gap=0.75)
            frame = self._clean_history_frame(self.primary.history(resolved, **request_kwargs))
            frame = self._annotate_history(frame, from_cache=False)
            if not frame.empty:
                self._history_cache_put(resolved, request_kwargs, frame)
            self._record(clean, "history_light", True, f"provider_symbol={resolved}; rows={len(frame)}")
            return frame
        except MarketDataRateLimitError as exc:
            self.mark_rate_limited(clean, source="Radar-Light")
            self._record(clean, "history_light", False, f"rate_limit: {exc}")
            raise
        except Exception as exc:
            self._record(clean, "history_light", False, str(exc))
            raise MarketDataError(str(exc)) from exc

    @traced("history")
    def get_history(self, symbol: str, **kwargs) -> pd.DataFrame:
        self.ensure_available()
        clean = self.validate_symbol(symbol)
        resolution = self.resolve(clean)
        resolved = resolution.provider_symbol
        if not resolved:
            return pd.DataFrame()

        request_kwargs = dict(kwargs)
        # New/recycled listings must start at the current security's actual
        # listing date. This is crucial for SPCX, whose ticker was previously
        # used by a different ETF, and also avoids an empty long-period query
        # on very young listings such as SKHY.
        if resolution.history_start and not request_kwargs.get("interval"):
            request_kwargs.pop("period", None)
            request_kwargs["start"] = resolution.history_start

        cached = self._history_cache_get(resolved, request_kwargs)
        if cached is not None:
            recovered=self._recover_empty_daily_tail(clean,resolved,request_kwargs,cached)
            if recovered is not cached:
                cached=self._annotate_history(recovered,from_cache=recovered.attrs.get('chsm_tail_recovery',{}).get('status')!='recovered')
                self._history_cache_put(resolved,request_kwargs,cached)
            note("cache",symbol=clean,operation="history")
            self._record(clean, "history", True, f"cache; provider_symbol={resolved}; rows={len(cached)}; start={resolution.history_start or '-'}")
            return cached

        try:
            frame = pd.DataFrame()
            last_rate_exc = None
            # An empty response is not a reason for three immediate identical
            # history requests. Try once, then the bounded recovery paths below.
            try:
                self._pace_request()
                frame = self._clean_history_frame(self.primary.history(resolved, **request_kwargs))
            except MarketDataRateLimitError as exc:
                self.mark_rate_limited(clean, source="Kursdaten")
                raise

            is_daily = str(request_kwargs.get("interval") or "1d").lower() in {"1d", "1day", "day"}

            # Direct Yahoo chart fallback. This bypasses yfinance's history
            # parser/cache and is the preferred recovery path for SKHY/SPCX.
            if is_daily and len(frame) < 10:
                try:
                    self._pace_request()
                    raw = self._clean_history_frame(_raw_yahoo_chart_history(resolved, **request_kwargs))
                    if len(raw) > len(frame):
                        frame = raw
                except MarketDataRateLimitError as exc:
                    self.mark_rate_limited(clean,source="Kursdaten-Fallback")
                    raise
                except Exception:
                    pass

            # Defensive second path for young listings if Ticker.history()
            # returns an unexpectedly short/empty frame. yf.download uses a
            # separate yfinance path and often succeeds when Ticker.history
            # temporarily does not. Do not use period=max for recycled tickers.
            if is_daily and len(frame) < 10:
                retry_kwargs = dict(request_kwargs)
                retry_kwargs.setdefault("interval", "1d")
                retry_kwargs.setdefault("progress", False)
                retry_kwargs.setdefault("threads", False)
                try:
                    self._pace_request()
                    alt = self._clean_history_frame(self.primary.download(resolved, **retry_kwargs))
                    if len(alt) > len(frame):
                        frame = alt
                except MarketDataRateLimitError:
                    raise
                except Exception:
                    pass

            # For ordinary (non-recycled) symbols only, a final max-history
            # retry can recover provider quirks without risking stale security
            # history.
            if is_daily and len(frame) < 10 and not resolution.history_start:
                try:
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs.pop("start", None)
                    fallback_kwargs.pop("end", None)
                    fallback_kwargs["period"] = "max"
                    self._pace_request()
                    alt = self._clean_history_frame(self.primary.history(resolved, **fallback_kwargs))
                    if len(alt) > len(frame):
                        frame = alt
                except MarketDataRateLimitError:
                    raise
                except Exception:
                    pass

            if len(frame) == 0 and last_rate_exc is not None:
                raise last_rate_exc

            frame = self._recover_empty_daily_tail(clean,resolved,request_kwargs,frame)
            frame = self._annotate_history(frame, from_cache=False)
            if not frame.empty:
                self._history_cache_put(resolved, request_kwargs, frame)
            self._record(
                clean,
                "history",
                True,
                f"provider_symbol={resolved}; rows={len(frame)}; start={resolution.history_start or '-'}",
            )
            return frame
        except MarketDataRateLimitError as exc:
            self.mark_rate_limited(clean, source="Kursdaten")
            self._record(clean, "history", False, f"rate_limit: {exc}")
            raise
        except Exception as exc:
            self._record(clean, "history", False, str(exc))
            raise MarketDataError(str(exc)) from exc

    def get_info_bundle(self, symbol: str) -> tuple[Any, Dict[str, Any]]:
        """Return a paced/cached ticker facade and supplemental info dict.

        The facade preserves statement/earnings interfaces and values, caches
        slow-changing data, and routes these accesses through provider protection.
        """
        self.validate_symbol(symbol)
        return self._supplement_cache.bundle(symbol)



_default_provider: Optional[MarketDataProvider] = None
_default_lock = threading.Lock()


def get_market_data_provider() -> MarketDataProvider:
    global _default_provider
    if _default_provider is None:
        with _default_lock:
            if _default_provider is None:
                _default_provider = MarketDataProvider()
    return _default_provider
