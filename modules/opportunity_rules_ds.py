"""Experimental daily rules. Only use the validated bars and volumes supplied by detect."""
from statistics import mean

EXTRA = ('Kapitulation & Gegenbewegung', 'Versteckte Akkumulation',
         'Bullische RSI-Divergenz', 'Volatilitätskompression (VCP)', 'Signalkombination')

HELP = (
    'Kapitulation sucht nach einem starken Abverkauf mit hohem Volumen und einer frischen Gegenbewegung. '
    'Akkumulation beschreibt auffällige Schlusskurse und Volumina in einer Seitwärtsphase. Wer kauft, ist unbekannt. '
    'Bei einer bullischen Divergenz liegt das zweite bestätigte Kurstief tiefer, der RSI(14) aber höher. '
    'VCP sucht drei enger werdende Fünf-Tage-Spannen mit steigenden Tiefs nahe dem Widerstand. '
    'Eine Kombination erfordert mindestens drei unterschiedliche Signalarten am selben Tag und im selben Zeithorizont. '
    'Verwandte Hinweise zählen einmal. Die Regeln sind experimentell und können sich statistisch überschneiden.'
)


def wilder_rsi(closes):
    changes = [b-a for a,b in zip(closes, closes[1:])]
    gain = mean(max(x, 0.) for x in changes[:14])
    loss = mean(max(-x, 0.) for x in changes[:14])
    values = [None]*14
    for i in range(14,len(closes)):
        if i > 14:
            gain = (13*gain + max(changes[i-1], 0.))/14
            loss = (13*loss + max(-changes[i-1], 0.))/14
        values.append(100*gain/(gain+loss) if gain+loss else 50.)
    return values


def extra_rules(o,h,l,c,v,dates,tr,add):
    # A recent new low, heavy turnover and a higher close after the washout.
    n = len(c)
    last = c[-1]
    if all(x is not None and x>0 for x in v[-23:]):
        for i in (n-2,n-3):
            peak = max(h[i-10:i])
            ratio = v[i]/mean(v[i-20:i])
            if (l[i] < min(l[i-20:i]) and l[i] <= .92*peak and ratio >= 1.8
                    and tr[i-1] >= 1.5*mean(tr[i-15:i-1]) and c[i] < c[i-1]
                    and min(l[i+1:]) >= l[i] and last > max(o[-1],c[-2],(h[i]+l[i])/2)):
                add(5,h[-1],l[i],f'Tief am {dates[i]} nach {100*(1-l[i]/peak):.1f} % Rückgang vom 10-Tage-Hoch. Volumen {ratio:.1f}-fach, obere Hälfte der Verkaufskerze zurückgewonnen',2,1)
                break

    # Close-location volume imbalance with repeated above-average up days.
    if all(x is not None and x>0 for x in v[-30:]):
        baseline = mean(v[-30:-10])
        pressure = sum(v[i]*(2*c[i]-h[i]-l[i])/(h[i]-l[i])
                       for i in range(-10,0) if h[i]>l[i])/sum(v[-10:])
        strong = sum(c[i]>c[i-1] and h[i]>l[i] and c[i]>=l[i]+.7*(h[i]-l[i])
                     and v[i]>=1.2*baseline for i in range(-10,0))
        if (abs(last/c[-11]-1)<=.03 and max(h[-10:])<=1.10*min(l[-10:])
                and strong>=3 and pressure>=.2 and last>c[-2] and last>=mean(c[-10:])):
            add(6,max(h[-10:]),min(l[-10:]),f'{strong} starke Anstiegstage mit erhöhtem Volumen in zehn Tagen. Kursänderung {100*(last/c[-11]-1):+.1f} %. Hinweis auf Kaufdruck',1,2)

    # Only strict pivots with two completed bars on either side. Use adjacent lows.
    pivots = [i for i in range(n-35,n-2)
              if l[i] < min(l[i-2:i]+l[i+1:i+3])]
    if len(pivots)>=2:
        a,b = pivots[-2:]
        if (b>=n-5 and b-a>=5 and l[b]<l[a] and min(l[b+1:])>l[b]
                and last>max(c[-2],c[b])):
            rsi = wilder_rsi(c)
            if rsi[a]<=40 and rsi[b]>=rsi[a]+5:
                add(7,max(h[b+1:]),l[b],f'Tief {l[a]:.2f} am {dates[a]} auf {l[b]:.2f} am {dates[b]} gefallen, RSI von {rsi[a]:.1f} auf {rsi[b]:.1f} gestiegen',2,2)

    # Three disjoint ranges ending today, no breakout already above resistance.
    windows = [slice(-15,-10),slice(-10,-5),slice(-5,None)]
    lows = [min(l[w]) for w in windows]
    spans = [max(h[w])-min(l[w]) for w in windows]
    line = max(h[-20:-1])
    if (0 < spans[2] <= .8*spans[1] and spans[1] <= .8*spans[0]
            and lows[0]<lows[1]<lows[2] and mean(c[-20:])<last<line
            and last>=lows[2]+.6*spans[2]):
        dry = all(x is not None and x>0 for x in v[-15:]) and mean(v[-5:])<=.8*mean(v[-15:-5])
        add(8,line,lows[2],'Drei engere 5-Tage-Spannen mit höheren Tiefs ('+
            ' → '.join(f'{x:.2f}' for x in spans)+')'+
            (', Volumen sinkt' if dry else ', ohne Volumenbestätigung'),2 if dry else 1,2)


def combine(signals, names, add):
    # Related rules cannot vote twice. Prefer nearby, short-eligible evidence.
    groups = ('Dynamik','Umkehr','Index','Struktur','Struktur',
              'Umkehr','Volumen','Dynamik','Struktur')
    family = dict(zip(names,groups))
    best = {}
    for hit in sorted(signals,key=lambda h:(-h['short'],-h['swing'],h['dist'])):
        best.setdefault(family[hit['kind']],hit)
    if len(best)<3:
        return
    short = [h for h in best.values() if h['short']]
    selected = short if len(short)>=3 else [h for h in best.values() if h['swing']]
    if len(selected)<3:
        return
    parts = sorted(h['kind'] for h in selected)
    before = len(signals)
    add(9,max(h['level'] for h in selected),min(h['floor'] for h in selected),
        f'{len(parts)} Signalarten gemeinsam · ' + ' + '.join(parts),
        2 if len(short)>=3 else 0, 2 if all(h['swing'] for h in selected) else 0)
    if len(signals)>before:
        signals[-1]['components'] = parts
