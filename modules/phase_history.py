"""First observation per ticker and session. No reconstructed past signals."""
from collections import defaultdict
from statistics import mean,median
from . import opportunities as op, trading_scores as ts, live_priorities as live
from . import setup_twins as ei
from .phase_one import KEY,INDEX,MIN_LIST,read_row


def tags_for(x):
    tags=['Alle']
    if x.get('phase'):tags.append('Phase · '+x['phase'])
    if x.get('defensive'):tags.append('Stärke an Minustagen')
    if x.get('leader'):tags.append('Erholungsführer')
    if x.get('tight'):tags.append('Kompression · '+x['bias'])
    if x.get('flow'):tags.append('Sektor · '+x['flow'])
    return tags


def capture(book,rows,items,now,finals=None,partial=False,before=None):
    history=book.setdefault(KEY,{})
    by_ticker={}
    full_hits={}
    refs=defaultdict(dict)
    sectors=defaultdict(dict)
    cache=book.setdefault(ei.CACHE,{})
    kinds=defaultdict(set)
    for event in book.get('events',{}).values():
        kinds[event['ticker'],event['day']].add(event['kind'])
    for row in rows:
        try:
            x=read_row(row,now)
        except (ValueError,TypeError,KeyError,IndexError,OverflowError):
            continue
        if row.get('_simulation_ej'):
            full_hits[x['ticker']]=row['_simulation_ej']
        x['full_setup']=['Setup · '+s for s in row.get('_full_kinds_ei',[])]
        extra=row[op.KEY]
        lamp=str(row.get('Ampel','')).strip()
        x['green']=lamp.startswith('🟢') if lamp.startswith(('🟢','🟡','⚪','🔴')) else None
        name=extra.get('etf')
        if x['market']=='US' and name in ('XLK','XLF','XLV','XLY','XLP','XLI','XLE','XLB','XLRE','XLU','XLC'):
            x['etf']=name
            sectors[name].update(extra.get('etf_closes') or {})
        by_ticker[x['ticker']]=x
        if x['idx']:
            refs[x['market']].update(x['bench'])
    prior=defaultdict(list)
    for e in history.values():
        if e['ticker'] in by_ticker and '20' not in e['results']:
            prior[e['ticker']].append(e)
    groups=defaultdict(list)
    for t,x in by_ticker.items():
        bars=x['bars']
        dates=[b['date'] for b in bars]
        index=refs[x['market']]
        for e in prior[t]:
            if e['day']>=x['day']:continue
            op.follow(e,bars,x['market'],price_only=True)
            if e.get('error'):continue
            start=dates.index(e['day'])
            for n in e['results']:
                if start+int(n)>=len(dates):continue
                end=dates[start+int(n)]
                if e.get('etf'):
                    prices=sectors.get(e['etf'],{})
                    s,z=op.num(prices.get(e['day'])),op.num(prices.get(end))
                    if s and s>0 and z and z>0:
                        e.setdefault('sector_returns',{}).setdefault(n,100*(z/s-1))
                e['end'][n]=end
                a,b=op.num(index.get(e['day'])),op.num(index.get(end))
                if a and a>0 and b and b>0 and e['index']==INDEX.get(x['market']):
                    e['benchmark'].setdefault(n,100*(b/a-1))
        if t in items:
            groups[x['market'],x['day']].append(t)
    for (m,day),tickers in groups.items():
        # A partial refresh cannot redefine the cross-sectional benchmark.
        count=len(tickers) if not partial else 0
        for t in tickers:
            ident=t+'|'+day
            if ident in history:continue
            x=items[t]
            extra_tags=['Setup · '+s for s in sorted(kinds[t,day])]
            tags=tags_for((before or {}).get(t,x))+extra_tags
            row=by_ticker[t]
            vector,similar=ei.chart(row)
            cache[t]=dict(day=day,matches=similar)
            scores=book.get(ts.KEY,{}).get(ident,{})
            history[ident]=dict(ticker=t,day=day,market=m,close=x['close'],seen=now.isoformat(),
                vector=vector,green=row['green'],etf=row.get('etf',''),
                index=INDEX.get(m,''),tags=tags,size=count,results={},benchmark={},end={},
                scores={h:scores.get(h) for h in ts.W},
                full=(finals or {}).get(t),full_tags=tags_for(x)+row['full_setup'] if finals and t in finals else [])
    from . import trade_simulation
    trade_simulation.capture(book,by_ticker,full_hits)
    live.trim(history)
    for t in list(cache):
        if t+'|'+cache[t]['day'] not in history:
            del cache[t]


def report(history,n,cost,full=False):
    key=str(n)
    groups=defaultdict(list)
    for e in history.values():
        groups[e['market'],e['day']].append(e)
    buckets=defaultdict(list)
    for (market,day),all_rows in groups.items():
        sample=[e for e in all_rows if not full or e.get('full') is not None]
        if not sample:continue
        def ok(e):
            return not e.get('error') and key in e['results'] and key in e['end']
        complete=(len(all_rows)>=MIN_LIST and all(ok(e) and e['size']==len(all_rows) for e in all_rows)
                  and len({e['end'][key] for e in all_rows})==1)
        baseline=mean(e['results'][key] for e in all_rows) if complete else None
        tops={}
        for h in ts.W:
            field='full' if full else 'scores'
            ranked=[e for e in sample if e[field].get(h) is not None]
            ranked.sort(key=lambda e:(-e[field][h],e['ticker']))
            if len(ranked)>5:
                tops[h]={e['ticker'] for e in ranked[:5]}
        for e in sample:
            tags=(e['full_tags'] if full else e['tags'])+['Top 5 '+h for h,tickers in tops.items() if e['ticker'] in tickers]
            net=e['results'][key]-cost/100 if ok(e) else None
            index=e['benchmark'].get(key)
            for tag in tags:
                buckets[market,e['index'],tag].append((net,
                    net-index if net is not None and index is not None else None,
                    net-baseline if net is not None and baseline is not None else None))
    result=[]
    for (m,idx,tag),values in sorted(buckets.items()):
        net,bench,pool=([v[i] for v in values if v[i] is not None] for i in range(3))
        result.append({'Markt':m,'Gruppe':tag,'Erfasst':len(values),'Messbar':len(net),
            'Netto %':median(net) if net else None,'Benchmark':idx or '–','Indexpaare':len(bench),
            'vs. Index (PP)':median(bench) if bench else None,'Listepaare':len(pool),
            'vs. Liste (PP)':median(pool) if pool else None})
    return result


def daily_comparison(history,n,cost,full=False):
    """Equal-weight, matched cohorts. Require all starting names and all endpoints."""
    groups=defaultdict(list)
    for e in history.values():
        groups[e['market'],e['day']].append(e)
    results=defaultdict(list)
    key=str(n)
    for (m,day),pool in groups.items():
        if len(pool)<MIN_LIST or any(e['size']!=len(pool) or e.get('error') or key not in e['results'] or key not in e['end'] for e in pool):continue
        if len({e['end'][key] for e in pool})!=1:continue
        baseline=mean(x['results'][key] for x in pool)
        sample=[e for e in pool if not full or e.get('full') is not None]
        field='full' if full else 'scores'
        for h in ts.W:
            ranked=[e for e in sample if e[field].get(h) is not None]
            if len(ranked)<=5:continue
            ranked.sort(key=lambda e:(-e[field][h],e['ticker']))
            picks=ranked[:5]
            net=mean(e['results'][key] for e in picks)-cost/100
            refs={e['benchmark'].get(key) for e in picks}
            idx=next(iter(refs)) if len(refs)==1 else None
            results[m,h].append((net,baseline,net-baseline,net-idx if idx is not None else None))
    out=[]
    for (m,h),data in sorted(results.items()):
        ext=[v[3] for v in data if v[3] is not None]
        out.append({'Markt':m,'Top 5':h,'Starttage':len(data),
                    'Netto %':mean(v[0] for v in data),'Liste %':mean(v[1] for v in data),
                    'vs. Liste (PP)':mean(v[2] for v in data),
                    'Benchmark':INDEX.get(m,'–'),'Indextage':len(ext),
                    'vs. Index (PP)':mean(ext) if ext else None})
    return out
