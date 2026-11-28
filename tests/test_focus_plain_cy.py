from copy import deepcopy
import pytest
from test_focus_reading_cx import package
from modules.focus_reading import interpret_focus
from modules.focus_zone_ui import render_focus_zones


def mu_example():
    # Reproduce the pasted price geometry, not a live MU market-data request.
    p=package(price=726.82/1.123,prev=726.82/1.123+1,low=726.82,high=735.04)
    p['references']=[dict(price=775.87,label='Weitere Fokus-Zone')]
    return p


@pytest.mark.parametrize('below',[False,True])
def test_distant_zone_explains_direction_without_inventing_active_trade(below):
    p=mu_example()
    if below:
        p['price']=850.;p['chart'][-1].update(open=851,high=852,low=849,close=850.)
    before=deepcopy(p);r=interpret_focus(p)
    assert r['state']=='far'
    assert ('unterhalb' if below else 'oberhalb') in r['headline']
    assert ('fällt' if below else 'steigt') in r['interesting']
    assert '726,82' in r['entry'] and '735,04' in r['entry']
    assert not r['invalid'] and r['counter'] is None and r['confirmation'] is None
    assert r['space_after_confirmation_pct'] is None and r['space_now_pct'] is None
    prose=' '.join(r[k] for k in ('headline','entry','interesting','against','position'))
    assert not any(term in prose for term in ('775,87','Gegenmarke','Rückeroberung','Geringer Spielraum','bullische','hinterherlaufen'))
    assert p==before


def test_mu_main_view_has_no_hypothetical_stop_or_repeated_technical_disclaimers():
    class UI:
        def __init__(self):self.depth=0;self.events=[]
        def expander(self,*args,**kwargs):return self
        def __enter__(self):self.depth+=1;return self
        def __exit__(self,*args):self.depth-=1
        def radio(self,label,options,**kwargs):return options[0]
        def caption(self,text):self.events.append((self.depth,'text',text))
        def write(self,text):self.events.append((self.depth,'text',text))
        def markdown(self,text):self.events.append((self.depth,'text',text))
        def info(self,text):self.events.append((self.depth,'text',text))
        def warning(self,text):self.events.append((self.depth,'text',text))
        def plotly_chart(self,*args,**kwargs):pass
        def dataframe(self,*args,**kwargs):self.events.append((self.depth,'table',None))
    ui=UI();render_focus_zones(ui,mu_example())
    main=' '.join(text for depth,kind,text in ui.events if depth==1 and kind=='text')
    assert '12,3 %' in main and '726,82' in main
    assert not any(term in main for term in ('hinfällig','775,87','Bestätigungsmarke','MA20','Gewinnwahrscheinlichkeit','CRV'))
    assert all(depth==2 for depth,kind,text in ui.events if kind=='table')


def test_nearby_zones_keep_concrete_confirmation_and_structure_boundaries():
    p=package(price=98,prev=98);r=interpret_focus(p)
    assert r['state']=='resistance' and r['confirmation'] is not None and r['invalid']
    assert r['counter'] is not None and r['space_after_confirmation_pct'] is not None
