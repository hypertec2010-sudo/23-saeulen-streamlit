# Pie-Entwicklung v30.21dj

Eigene, nicht empirisch kalibrierte Startregeln für einen Papierplan. Alle
Kurs- und Trendwerte verwenden die passende abgeschlossene Tagesbasis des
jeweiligen Titels. Die Hauptampel wird nicht als Gewichtungseingang verwendet.

## Entwicklung und Kandidatenstatus

Die folgenden Prüfungen laufen in dieser Reihenfolge:

| Entwicklung | Beleg | Signalwirkung |
|---|---|---|
| Frischer Strukturbruch | Neues 20-Kerzen-Schlusstief mit 0,1 ATR Toleranz oder frisches bestätigtes bärisches Muster nach bestehender Swing-Handelsnähe | Reduktionskandidat |
| Erholung weit gelaufen | Abstand über EMA10 mehr als 2 ATR, oder mehr als 3 ATR und 6 % Anstieg über drei Intervalle, oder passende belegte Extended-Frühindikation | Bestand beobachten; keine zusätzliche signalbedingte Aufstockung |
| Frühe Erholung bestätigt | Passendes frisches Frühpaket mit Kursbeleg und mindestens drei unterschiedlichen Hinweisarten, Preis über Bestätigungsmarke und nicht unter Invalidierung | Kandidat für begrenzte Wiederaufstockung; Zusatzprüfungen nötig |
| Schwach, zunehmend stabil | Passende Watch-Frühindikation; oder schwacher mittlerer Trend mit nicht negativer 5T-Entwicklung, steigender/stabiler EMA10 über drei Intervalle und Preis auf/über EMA10 | Halten/Beobachten; keine Reduktion allein aus alten Verlusten |
| Schwach, weiter nachlassend | Unter fallender MA50, mindestens 5 % Verlust über 20 Intervalle; zusätzlich mindestens 2 % Verlust über fünf Intervalle bei Preis unter und weiter fallender EMA10 | Reduktionskandidat |
| Schwach, kein neuer Abwärtsimpuls | Mittlerer Schwächefilter, aber ohne obige neue Verschlechterung | Halten/Beobachten |
| Stabiler Aufwärtstrend | Über steigender MA50 und EMA10 sowie positive 5T- und 20T-Entwicklung | Aufstockungskandidat; Zusatzprüfungen nötig |
| Ohne klare Entwicklung | Keine der obigen hinreichenden Entwicklungen | Gewicht beibehalten |
| Daten fehlen | Paket-/Ticker-/Datum-/Kursprüfung nicht bestanden | Keine signalbedingten Käufe |

Ein passendes Frühpaket benötigt die bestehende Policy, denselben Markt,
Tagesstand und Schlusskurs, vorhandene datierte Familienbelege und eine
positive Invalidierungsreferenz. Jede Familie zählt einmal: Kurs, Momentum,
Volumen, Umkehrmuster. Eine frühe Erholung braucht Kurs plus mindestens zwei
weitere Familien und die frische Kursbestätigung. RSI und MACD zählen zusammen
als Momentum. Ein Strukturbruch hat Vorrang vor positiven Hinweisen.

## Relativer Vergleich im Pie

Mindestens drei Titel und ein vollständiger frischer Beleg für alle gewählten
Pie-Titel. Verwendet werden die letzten 21 gemeinsamen Datumsstände mit fünf
und 20 gemeinsamen Kursintervallen. Der letzte gemeinsame Stand darf höchstens
vier Kalendertage hinter einer lokalen aktuellen Tagesbasis liegen. Es werden
keine späteren lokalen Kerzen in einen älteren gemeinsamen Rang gemischt.

Vergleichswert = (Kursänderung über fünf gemeinsame Intervalle + Kursänderung
über 20 gemeinsame Intervalle) / 2. Gleichstände erhalten den mittleren Rang.
Ranganzeige: 100 = stärkster, 0 = schwächster Titel im gewählten Korb. Dies ist
keine Qualitätsnote, Gewinnwahrscheinlichkeit oder Aussage über den Gesamtmarkt.

Die Rangwerte sind lokale Kursänderungen ohne Dividenden und FX-Effekte. Sie
sind keine Total-Return- oder EUR-Depotperformance. Der Vergleich bleibt
bewusst von der datierten Positionsbewertung in Basiswährung getrennt.

Relative Führung bedeutet oberes Drittel plus mehr als 0,5 Prozentpunkte
Vorsprung des Vergleichswerts gegenüber dem Median. Ein insgesamt schwacher
Korb erzeugt allein dadurch keinen Kaufkandidaten. Fehlende Rangdaten werden
nicht als Stärke gewertet. Eine bestätigte frühe Erholung erhält ohne diesen
relativen Führungshinweis keine zusätzliche Wiederaufstockung.

## Ziele und Umsetzung

Referenzgewicht = eingestellte maximale Aktienquote / Anzahl ausgewählter
Pie-Titel. Nach den eingestellten zwei oder drei bestätigten Tagesständen:

- Reduktionskandidat: höchstens 0,5× Referenzgewicht, ohne schwache Untergewichte
  deshalb aufzustocken.
- Aufwärtstrend: bis zum Referenzgewicht; mit relativer Führung bis 1,25×.
  Im unteren relativen Drittel keine zusätzliche Aufstockung. Ein schlechter
  Rang allein löst keine Reduktion aus. Ein bereits höheres Gewicht wird
  wegen des Aufstockungsziels allein nicht reduziert.
- Frühe Erholung: nur mit relativer Führung und den Zusatzprüfungen bis 0,75×
  Referenzgewicht, maximal halbe normale positive Schrittgröße je Prüfung.
  Bereits größere Bestände werden deswegen nicht auf dieses kleinere Ziel reduziert.
- Stabilisierung, Extended oder neutrales/unklares Bild: keine signalbedingte
  Gewichtsanpassung. Eigenständige Risikogrenzen gelten dennoch.

Zusatzprüfungen für Aufstockungen: keine bekannte Earnings-Sperre, zur Aktie,
Preisreferenz und Tagesbasis passende aktuelle Risikobasis, CRV zulässig und
mindestens eingestelltes Mindest-CRV. Diese Prüfungen gelten ebenfalls bei
weißer/roter Hauptampel; allein deren Farbe erlaubt oder verhindert keine Pie-Aufstockung.

Einzelwert-, Gruppen-, Aktienquoten-, Cash-, Mindeständerungs-, Schritt- und
Gesamtvolumengrenzen bleiben aktiv. Eine halbe Erholungsschrittgröße unterhalb
der Mindeständerung führt zu keiner Ausführung. Risikogrenzen können ein
Entwicklungssignal überlagern und werden als eigener Änderungsgrund angezeigt.
Freies Budget wird nicht automatisch vollständig auf andere Titel verteilt.
Kosten und Steuern sind in den vorgeschlagenen Beträgen nicht abgezogen.

## Speicherung und Vergleich

Neue Signalpolicy: `pie_signal_v30.21dj`. Das bisherige nutzerbezogene
Buchformat bleibt kompatibel. Frühere Historie bleibt erhalten; Einträge ohne
diese neue Signalpolicy zählen nicht als Bestätigung. Auch ein Wechsel zwischen
Erholung und Aufwärtstrend beginnt eine neue Zustandsbestätigung. Je Tagesbasis
zählt eine Beobachtung; maximal 14 Kalendertage Abstand für eine Bestätigungsfolge.

Mit **Pie und diesen Prüfstand speichern** werden Zustände, Rang-/Fensterdaten,
Regelversion und vorgeschlagene Gewichte gespeichert. Alte Papierprüfstände
werden nicht mit neuen Regeln am selben Datum überschrieben. Der bestehende
offline Renditevergleich verwendet nur Prüfstände dieser Regelversion und
derselben Basiswährung. Er benötigt weiterhin passende Total-Return-Indizes
und setzt Signale frühestens am nächsten gelieferten Schlussstand um.

## Forschungskontext und Grenzen

Die Unterscheidung zwischen eigener Trendentwicklung und relativem Vergleich
ist in der Momentum-Literatur etabliert. Daraus folgt keine Validierung der
hier gewählten kurzen Fenster, Frühhinweise, Faktoren oder Schwellen. Die
Originalstudie betrachtet andere Instrumente und wesentlich längere Fenster.
Transaktionskosten und Umsetzung sind gesondert zu prüfen.

Primärquellen zum Begriffskontext, nicht als Nachweis dieser Regeln:
- https://www.aqr.com/insights/research/journal-article/time-series-momentum
- https://www.aqr.com/insights/research/working-paper/implementing-momentum-what-have-we-learned
