"""Use only frames already obtained by the candidate radar."""
import pandas as pd
from . import opportunities as op, trading_scores as ts, live_priorities as live
from .chart_patterns import build_chart_patterns


def evidence(result,now,light=None):
    if not result.get('history_metadata'):
        result=dict(result,history_metadata=result['df'].attrs.get('chsm_history') or {})
    p=build_chart_patterns(result,now=now)
    extra=op.evidence(result,p)
    row={'Ticker':result['ticker'],'__chart_patterns':p,op.KEY:extra,'__focus_zones':result.get('focus_zones_pkg')}
    if light and light[op.KEY].get('date')==extra.get('date'):
        row['Radar-Light-Score']=light.get('Radar-Light-Score')
    return row


def complete(items,records,book,now,fallback=None):
    now=pd.Timestamp(now)
    history=book.setdefault(ts.FULL,{})
    pending=live.pending(history)
    seen=set()
    for item in items:
        ticker=item['ticker']
        try:
            row=records[ticker]
            bars,_,hits,_=op.inspect_row(row,book,now)
            score=ts.calculate(row,bars,hits,history)
            row['_simulation_ej']=dict(hits=hits,day=bars[-1]['date'],close=bars[-1]['close'],seen=now.isoformat())
            row['_full_kinds_ei']=sorted({hit['kind'] for hit in hits})
            item['trading']=score
            ident=ticker+'|'+bars[-1]['date']
            first=ident not in history
            ts.observe(history,pending,row,bars,score,now)
            if first and ident in history and 'rr_package' in item and 'model_rr' in history[ident]:
                from .radar_dashboard import ratios
                current,entry=ratios(item)
                history[ident]['technical_rr']={'Jetzt':current,'Entry':entry}
            seen.add(ticker)
        except (KeyError,ValueError,TypeError,IndexError,OverflowError):
            continue
    # Revisit former finalists even when they no longer qualify for full analysis.
    for ticker in set(pending).intersection(fallback or {})-seen:
        try:
            row=fallback[ticker]
            bars,_=op.validated(row,now)
            ts.observe(history,pending,row,bars,None,now)
        except (KeyError,ValueError,TypeError,IndexError,OverflowError):
            continue
    live.trim(history)


def pattern_book(payload,records,storage,now):
    if not payload.get('completed'):return
    try:
        key,book=op.read(storage,identity(payload),True)
    except Exception:
        key,book=None,dict(scores={})
    complete(payload['rows'],records,book,pd.Timestamp(now))
    try:
        payload['signals_saved']=bool(key and storage.save_namespace(key,book) and not storage.degraded)
    except Exception:
        payload['signals_saved']=False


def identity(payload):
    return ('radar-light-dr',payload['universe'],payload['style'],payload['symbols_hash'])


def current(item,now,fresh):
    s=item.get('trading')
    if not fresh or not s:return {}
    try:
        return s if s['day']==op.completed_day(pd.Timestamp(now),op.market_for(item['ticker'])).isoformat() else {}
    except (ValueError,KeyError,TypeError):return {}


def render(st,storage,payload,now,fresh):
    if not any('trading' in i for k in ('rows','preselection') for i in payload.get(k,[])):return
    try:
        _,book=op.read(storage,identity(payload))
    except Exception:
        book={}
    if not payload.get('signals_saved'):
        st.warning('Der neue Score-Verlauf wurde nicht sicher gespeichert.')
    for source,title,key in [('preselection','Radar-Light',ts.KEY),('rows','Chartmuster' if payload['style']=='Chartmuster' else 'Vollanalyse',ts.FULL)]:
        items=payload.get(source,[])
        if not items:continue
        with st.expander('Trading-Scores · '+title,expanded=source=='rows'):
            records=[]
            for item in items:
                score=current(item,now,fresh)
                record={'Ticker':item['ticker']}
                for name in ts.W:
                    record[name]=score.get(name)
                    record['Δ '+name]=score.get('delta',{}).get(name)
                record.update({'Fokus':score.get('focus','–'),'Abdeckung %':score.get('coverage',{}).get('Kurzfrist'),
                               'Stand':score.get('day','nicht aktuell prüfbar'),
                               'Vergleich':score.get('previous',{}).get('day','–')})
                records.append(record)
            st.dataframe(pd.DataFrame(records),hide_index=True)
            st.caption('Spaltenkopf zum Sortieren anklicken. Δ in Punkten zum früheren erfassten Tag derselben Stufe. Fehlende Index- oder Volumendaten verringern die Abdeckung.')
            choices={i['ticker']:i['trading'] for i in items if current(i,now,fresh)}
            if choices:
                ticker=st.selectbox('Score erklären · '+title,list(choices),key='ea_detail_'+key)
                ts.explain(st,choices[ticker])
            ts.outcomes(st,book.get(key),'ea_'+key)
