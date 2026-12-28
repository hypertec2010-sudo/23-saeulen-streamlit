"""One Live-Score reference per user, market symbol and monitor profile."""
import json
from hashlib import sha256
import pandas as pd
from . import opportunities as op

SHORT = 'Kurzfrist / Trading'
SWING = 'Swing / 1-4 Wochen'


def profile(value):
    return SWING if str(value).startswith('Swing') else SHORT


def signature(row):
    # Compare inputs, not retrieval times. Never join on just ticker/date.
    p, extra = row['__chart_patterns'], row[op.KEY]
    payload = [p.get('currency'), p['chart'], extra['volumes'], extra['index'], extra['bench']]
    return sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def local_score(result, horizon):
    from .live_monitor import _v212_monitor_status_from_decision
    return _v212_monitor_status_from_decision(dict(result), None, style_name='Charttechnik',
                                              live_horizon=profile(horizon), score_only=True)


def reference(storage, horizon, rows, now, *, capture=False, single=False):
    """Keep outcomes elsewhere. A matching monitor reading takes precedence."""
    horizon = profile(horizon)
    key, shared = op.read(storage, ('shared-live-dz','Charttechnik',horizon),capture)
    scores = shared['scores']
    if not capture and not single:
        return scores
    latest = shared.setdefault('latest',{})
    changed = False
    for row in rows:
        try:
            if row.get('Live-Horizont') and profile(row['Live-Horizont']) != horizon:
                continue
            bars, score, _, _ = op.inspect_row(row,shared,now)
            ticker, day = row['Ticker'], bars[-1]['date']
            digest = signature(row)
            old = latest.get(ticker,{})
            if single and old.get('source')=='live' and old.get('day')==day:
                if old.get('digest')==digest:
                    row['Live-Score'] = old['score']
                    row['source'] = 'Screener · identische Tagesdaten'
                # An individual analysis must never displace a live reading.
                continue
            if not capture or score is None:
                continue
            if old.get('day','') > day:
                continue
            stamp = pd.Timestamp(row[op.KEY]['fetched']).isoformat()
            if (old.get('day')==day and (single or old.get('source')=='live')
                    and pd.Timestamp(old['stamp']) > pd.Timestamp(stamp)):
                continue
            point = dict(day=day,score=score,stamp=stamp,digest=digest,source='single' if single else 'live')
            if old==point:
                continue
            latest[ticker] = point
            past = scores.setdefault(ticker,{})
            past[day] = score
            scores[ticker] = {d:past[d] for d in sorted(past)[-8:]}
            changed = True
        except (ValueError,TypeError,KeyError,IndexError,OverflowError):
            continue
    if changed and (not storage.save_namespace(key,shared) or storage.degraded):
        raise ValueError('Gemeinsamer Scoreverlauf nicht gespeichert')
    return scores


def attach(st, storage, scope, book, rows=(), now=None, *, capture=False):
    if len(scope)!=3 or scope[1]!='Charttechnik':
        return book
    try:
        history = reference(storage,scope[2],rows,now,capture=capture)
    except Exception:
        history = {}
        st.warning('Gemeinsamer Live-Score-Verlauf fehlt. Signalbeschleunigung derzeit nicht prüfbar.')
    # Never copy other watchlists into the outcome store.
    return dict(book,scores={t:history[t] for t in set(book['scores'])|{r.get('Ticker') for r in rows} if t in history})
