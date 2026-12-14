"""Preserve native units from an already received Yahoo history response.

Reads only materialized object dictionaries. Never accesses lazy metadata,
FastInfo or get_history_metadata, which may trigger additional HTTP requests.
"""
import pandas as pd

KEY='chsm_native_quote'


def attach(frame,metadata,symbol):
    if not isinstance(frame,pd.DataFrame):return frame
    out=frame.copy();meta=metadata if isinstance(metadata,dict) else {}
    currency=meta.get('currency');reported=str(meta.get('symbol') or symbol).strip().upper()
    if isinstance(currency,str) and currency.strip() and reported==str(symbol).strip().upper():
        out.attrs[KEY]={'currency':currency.strip(),'symbol':reported,'source':'Yahoo chart response'}
    return out


def from_loaded_ticker(frame,ticker,symbol):
    values=vars(ticker) if hasattr(ticker,'__dict__') else {}
    history=values.get('_price_history')
    loaded=vars(history) if history is not None and hasattr(history,'__dict__') else {}
    return attach(frame,loaded.get('_history_metadata'),symbol)
