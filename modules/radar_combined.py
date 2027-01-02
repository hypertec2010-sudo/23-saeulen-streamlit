"""One quota-based shortlist, calculated exclusively from the existing light rows."""
from math import isfinite

COMBINED = '⭐ Beste Chancen – Kurzfrist & Swing'
SHORT, SWING = 'Kurzfrist', 'Swing'
GAIN, TURN, FILL, LEGACY = 'Verbesserung', 'Frühe Trendwende', 'Nachgerückt', 'Klassisch'
CAP = 15


def default_profile(style):
    return 'Klassisch' if style == 'Chartmuster' else COMBINED


def turning(parts):
    return bool(len(parts)==9 and parts[1]>=70 and parts[6]<=40 and parts[0]>50)


def valid(n):
    return type(n) in (float,int) and isfinite(n)


def shortlist(lights, limit=CAP):
    """Alternate the two leaders, skip overlaps, then add specialists and reserves."""
    rows = {}
    for item in lights:
        rows.setdefault(item['ticker'],item)
    limit = min(len(rows),CAP,max(0,int(limit)))
    scores = {}
    for t,item in rows.items():
        s=item.get('trading') or {}
        if (item.get('signal_checked') and s.get('ticker')==t and s.get('day')==item.get('signal_day')
                and any(valid(s.get(h)) for h in (SHORT,SWING))):
            scores[t]=s
    def points(t,h):
        n=scores[t].get(h)
        return n if valid(n) else -1
    def best(t):
        return max(points(t,SHORT),points(t,SWING))
    def gain(t):
        d=scores[t].get('delta',{})
        return max([0]+[d[h] for h in (SHORT,SWING) if valid(d.get(h)) and points(t,h)>=0])
    def parts(t):
        return scores[t].get('parts',{}).get(SHORT,[])
    def classic(t):
        x=rows[t].get('phase_one',{})
        return (-int(bool(x.get('leader'))),-int(x.get('bias')=='aufwärts'),
                -int(x.get('flow')=='Zulegen'),-rows[t]['light_score'],t)
    chosen={}
    def take(order,reason,count=1):
        for t in order:
            if len(chosen)>=limit or not count:break
            if t not in chosen:
                chosen[t]=reason
                count-=1
    lists={h:sorted((t for t in scores if points(t,h)>=0),
                    key=lambda t:(-points(t,h),classic(t))) for h in (SHORT,SWING)}
    for _ in range(6):
        for h in (SHORT,SWING):
            take(lists[h],h)
    take(sorted((t for t in scores if gain(t)>0),key=lambda t:(-gain(t),-best(t),t)),GAIN,2)
    take(sorted((t for t in scores if points(t,SHORT)>=0 and turning(parts(t))),
                key=lambda t:(-parts(t)[1],-points(t,SHORT),t)),TURN)
    by_score=sorted(scores,key=lambda t:(-best(t),classic(t)))
    take(by_score,FILL,limit)
    # Retain the established prefilter only when no trading score was computable.
    if not scores:take(sorted(rows,key=classic),LEGACY,limit)
    order=list(chosen)+[t for t in by_score if t not in chosen]
    order.extend(t for t in sorted(rows,key=classic) if t not in scores and t not in chosen)
    return [dict(rows[t],selection_reason=chosen.get(t,'')) for t in order]
