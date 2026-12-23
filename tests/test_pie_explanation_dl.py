from copy import deepcopy
import pytest
from modules import pie_planner as pp
from modules.pie_explanation import explain, CHECK_COLUMN
from test_pie_development_dj import recovery_cohort, hist_for, curve
from test_pie_planner_dc import holdings, loose, NOW, DATE


def recovery(**kwargs):
    rows=recovery_cohort()
    args=dict(cash=300,history={},rules=loose(),now=NOW)
    args.update(kwargs)
    return pp.plan(holdings(('A','B','C'),(100.,300.,300.),('X','Y','Z')),rows,**args)


def test_preview_is_unsaved_and_explanation_does_not_mutate_plan():
    p=recovery();before=deepcopy(p)
    rows=explain(p)
    assert rows[0]['Prüfstand']=='Aktueller Tagesstand noch nicht gespeichert'
    assert '1/2' in rows[0][CHECK_COLUMN]
    assert rows[0]['Entwicklung']=='Frühe Erholung erkannt'
    assert p==before


def test_saved_day_counts_once_and_new_closed_day_completes_confirmation():
    p=recovery();h=p['history']
    assert explain(p,h)[0]['Prüfstand']=='Tagesstand gespeichert'
    again=recovery(history=h)
    assert again['rows'][0]['Bestätigte Stände']==1
    mature=recovery(history=hist_for(recovery_cohort()))
    assert mature['rows'][0]['Bestätigte Stände']==2
    assert mature['rows'][0]['Änderung pp']>0
    assert 'Änderung vorgeschlagen' in explain(mature)[0][CHECK_COLUMN]


@pytest.mark.parametrize('bad',['crv','eligible','leader','weight'])
def test_future_gates_visible_even_at_one_of_two_confirmations(bad):
    p=recovery();s=p['signals']['A']
    if bad=='crv':s['crv']=.5;expected='CRV 0.50 unter'
    elif bad=='eligible':s['crv_eligible']=False;expected='CRV-Beleg fehlt'
    elif bad=='leader':s['rank']=0;expected='obere Pie-Drittel'
    else:p['rows'][0]['Ist %']=60;expected='Regelziel bereits'
    msg=explain(p)[0][CHECK_COLUMN]
    assert '1/2' in msg and expected in msg


def test_missing_peer_note_and_combined_gates_are_explicit():
    p=recovery();p['signals']['A'].update(rank=None,peer_note='Vergleich unvollständig.',crv=None)
    msg=explain(p)[0][CHECK_COLUMN]
    assert 'unvollständig' in msg and 'CRV-Beleg fehlt' in msg and '1/2' in msg


def test_changed_regime_on_same_day_is_not_marked_saved():
    p=recovery();h=deepcopy(p['history']);h['A'][DATE]['regime']='strong'
    assert 'noch nicht gespeichert' in explain(p,h)[0]['Prüfstand']


def test_unknown_data_never_marked_as_saved():
    p=recovery();p['signals']['A'].update(fresh=False,state='unknown',reason='Tagesstand nicht aktuell.')
    rows=explain(p,p['history'])
    assert rows[0]['Prüfstand']=='Kein frischer Tagesstand'
    assert 'nicht aktuell' in rows[0][CHECK_COLUMN]


def test_minimum_and_turnover_constraints_are_exposed():
    p=recovery(history=hist_for(recovery_cohort()),rules=loose(step=.5,minimum=.5))
    assert p['rows'][0]['Änderung pp']==0
    assert 'Mindeständerung' in explain(p)[0][CHECK_COLUMN]
    p=recovery(history=hist_for(recovery_cohort()),rules=dict(loose(),turnover=.1))
    assert p['rows'][0]['Änderung pp']==0
    assert 'Gesamtvolumengrenze' in explain(p)[0][CHECK_COLUMN]


def test_risk_reduction_does_not_claim_confirmation_is_a_prerequisite():
    row=curve(kind='strong')
    p=pp.plan(holdings(('HALO',),(900.,),('X',)),[row],cash=100,now=NOW)
    msg=explain(p)[0][CHECK_COLUMN]
    assert p['rows'][0]['Änderung pp']<0
    assert msg.startswith('Reduktion wegen Risikogrenze vorgeschlagen, unabhängig')


def test_reference_target_does_not_change_with_display_label():
    p=recovery(history=hist_for(recovery_cohort()))
    old=[(r['Vorschlag %'],r['Änderung pp'],r['Pie-Rang %']) for r in p['rows']]
    rows=explain(p)
    assert [(r['Vorschlag %'],r['Änderung pp'],r['Pie-Rang %']) for r in rows]==old


def test_saved_old_policy_observation_is_not_marked_current():
    p=recovery();h=deepcopy(p['history']);h['A'][DATE]['signal_policy']='old'
    assert 'noch nicht gespeichert' in explain(p,h)[0]['Prüfstand']
