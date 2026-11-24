"""Offline before/after workload comparison; injects all provider boundaries."""
import ast
import requests

def forbidden_network(*a,**kw):raise AssertionError("Live network forbidden in workload check")
requests.sessions.Session.request=forbidden_network
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import numpy as np
from modules.provider_manager import MarketDataProvider
from modules import provider_trace as tr

fields=['currentRatio','debtToEquity','earningsGrowth','freeCashflow','grossMargins','operatingCashflow','operatingMargins','profitMargins','quickRatio','returnOnAssets','returnOnEquity','revenueGrowth']
base_info={k:.2 for k in fields}
base_info.update(recommendationMean=2.,numberOfAnalystOpinions=10,recommendationKey='buy',targetMeanPrice=110.,earningsTimestamp=2_000_000_000)
class Raw:
    def get_info(self):return dict(base_info)
    def __getattr__(self,name):return pd.DataFrame()
class Primary:
    name='offline fake'
    def ticker(self,s):return Raw()
    def history(self,s,**kw):return pd.DataFrame({'Close':[100.]*60},index=pd.bdate_range(end='2026-11-20',periods=60))
results=[]
for folder in ['chsm_cs','chsm_ct']:
    provider=MarketDataProvider(primary=Primary())
    provider.resolve=lambda s:SimpleNamespace(provider_symbol=s,history_start=None)
    provider.resolve_symbol=lambda s:s
    # Preserve counting at the real pacing boundary while avoiding sleeps.
    def pace(**kw):provider.ensure_available();tr.note('request')
    provider._pace_request=pace
    names={'load_data','derive_fundamentals_from_statements','extract_analyst_data','extract_earnings_data','normalize_missing','first_existing_row','latest_valid','previous_valid'}
    tree=ast.parse((Path(folder)/'legacy_app.py').read_text());nodes=[]
    for n in tree.body:
        if isinstance(n,ast.FunctionDef) and n.name in names:n.decorator_list=[];nodes.append(n)
    env=dict(pd=pd,np=np,_market_provider_v2845a=provider)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<actual legacy functions>','exec'),env)
    total=0;outputs=[]
    for i in range(19):
        with tr.capture('T'+str(i)) as packet:hist,info=env['load_data']('T'+str(i))
        total+=packet['operations'];outputs.append({k:v for k,v in info.items() if not k.startswith('_chsm')})
    results.append((total,outputs))
    print(folder+': 19 cold-load ticker data pipelines, all fillable fields supplied by info: '+str(total)+' central provider operations')
assert results[0][1]==results[1][1]
assert results[0][0]==171 and results[1][0]==38
print('Derived info outputs identical. Benchmarks, quote fallbacks and internal yfinance HTTP calls are outside this measured sub-pipeline.')
