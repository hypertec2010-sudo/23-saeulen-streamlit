"""Read-only explanation of Pie decisions; no persistence or market queries."""
from copy import deepcopy
from modules.pie_regime import SIGNAL_POLICY

RANK_COLUMN = 'Relative Kursstärke im Pie (0–100)'
CHECK_COLUMN = 'Was fehlt zur Änderung?'


def saved_observation(signal, history):
    prior = (history.get(signal['ticker']) or {}).get(signal.get('basis_date')) or {}
    return bool(signal.get('fresh') and all(
        prior.get(k) == v for k, v in {
            'state': signal['state'], 'regime': signal.get('regime'),
            'signal_policy': SIGNAL_POLICY,
        }.items()))


def explain(proposal, saved_history=None):
    """Explain all entry gates, including ones hidden behind confirmation gating.

    Retain the engine's original columns/values for compatibility. UI aliases
    and labels belong to the display copy only. A preview is not a saved check.
    """
    rows = deepcopy(proposal['rows'])
    cfg = proposal['rules']
    base = cfg['max_equity'] / len(rows)
    for row in rows:
        signal = proposal['signals'][row['Ticker']]
        state = signal['state']
        regime = signal.get('regime')
        messages = []
        count = row['Bestätigte Stände']
        if state in {'increase', 'reduce'}:
            if count < cfg['confirmations']:
                messages.append(f"Weitere Bestätigung nötig ({count}/{cfg['confirmations']}); gleicher Entwicklungszustand an einem anderen abgeschlossenen Tagesstand.")
            if state == 'increase':
                crv = signal.get('crv')
                if not signal.get('crv_eligible') or crv is None:
                    messages.append('Aktueller verwendbarer CRV-Beleg fehlt.')
                if crv is not None and crv < cfg['min_crv']:
                    messages.append(f"CRV {crv:.2f} unter Mindestwert {cfg['min_crv']:.2f}.")
                rank = signal.get('rank')
                leader = rank is not None and rank >= 100 * 2 / 3 - 1e-9 and signal.get('peer_advantage', 0) > .5
                if regime == 'recovery':
                    if not leader:
                        if rank is None:
                            messages.append('Relativer Führungshinweis fehlt: ' + signal.get('peer_note', 'Kein vollständiger Pie-Vergleich.'))
                        else:
                            messages.append('Frühe Erholung braucht das obere Pie-Drittel und mehr als 0,5 Prozentpunkte Vorsprung zum mittleren Vergleichswert.')
                    objective = base * .75
                else:
                    if rank is not None and rank < 100 / 3 - 1e-9:
                        messages.append('Kursstärke im unteren Pie-Drittel verhindert zusätzliche Aufstockung.')
                    objective = base * (1.25 if leader else 1.)
                objective = min(objective, cfg['max_stock'])
                if row['Ist %'] >= objective - 1e-9:
                    messages.append(f"Bestehendes Gewicht erreicht das signalabhängige Regelziel bereits ({objective:.2f} %); kein zusätzlicher Aufstockungsbedarf.")
            elif count >= cfg['confirmations'] and row['Ist %'] <= base * .5 + 1e-9:
                messages.append('Bestehendes Gewicht liegt bereits auf/unter dem Reduktionsziel.')
        else:
            messages.append(signal['reason'])
        if row.get('Umsetzungsgrenzen'):
            messages.append(row['Umsetzungsgrenzen'])
        # Caps can produce reductions independently of signal confirmation.
        if any(s in row['Begründung'] for s in ('Einzelwertgrenze', 'Gruppengrenze', 'Aktienquote')):
            messages.append('Risikogrenzen beeinflussen das Regelziel; siehe Begründung.')
        delta = row['Änderung pp']
        if abs(delta) > 1e-9:
            prefix = 'Änderung vorgeschlagen.'
            if row['Änderungsgrund'] == 'Risikogrenze':
                prefix = 'Reduktion wegen Risikogrenze vorgeschlagen, unabhängig von der Signalbestätigung.'
            if messages:
                prefix += ' Weitere Hinweise: ' + ' '.join(messages)
            row[CHECK_COLUMN] = prefix
        else:
            row[CHECK_COLUMN] = ' '.join(messages) or 'Regelziel ergibt aktuell keinen umsetzbaren Änderungsschritt.'
        if not signal.get('fresh'):
            row['Prüfstand'] = 'Kein frischer Tagesstand'
        elif saved_observation(signal, saved_history or {}):
            row['Prüfstand'] = 'Tagesstand gespeichert'
        else:
            row['Prüfstand'] = 'Aktueller Tagesstand noch nicht gespeichert'
        if regime == 'recovery':
            row['Entwicklung'] = 'Frühe Erholung erkannt'
    return rows
