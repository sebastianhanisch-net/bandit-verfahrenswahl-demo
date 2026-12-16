# Welches Verfahren? Eine Regel und ihre Probe – Streamlit-Demo

**[▶ Live-Demo](https://sebastianhanisch-bandit-verfahrenswahl-demo.streamlit.app/)**

Zehntes Stück der Reihe „Bandits: Entscheiden, während man lernt“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die vorigen Stücke haben je eine Annahme des einfachen Bandit-Modells verletzt. Hier steht daraus eine **Auswahlregel** (fünf Fragen an das Problem, eine Empfehlung) und die **Messung, wie oft sie trifft**. Laufendes Beispiel: Ladestationen, von denen man die zuverlässigste finden will.

**Kurz:** Kein Verfahren der Reihe gewinnt überall. Die nachträglich überarbeitete Regel v2 nennt auf 27 frischen Zellen (neue Zufalls-Seeds, teils neue Parameter) in 26 Fällen mindestens ein Verfahren, das nicht schlechter ist als das beste gemessene; die vorher eingefrorene Regel v1 in 22. Drei der vier zusätzlichen Treffer kommen von einem zweiten genannten Verfahren (v2 nennt im Mittel 1,44 statt 1,19), einer (C6) von der neuen Schwelle 47 beim Merkmal. **Streng gezählt** (jedes empfohlene Verfahren ist gut) steht es mit dem Zufalls-Seed der Tabelle 19 gegen 19; bei 8 von 9 Zufalls-Seeds ist v1 streng mindestens so gut. **v2 ist streng nicht besser.**

## Warum dieses Problem

Für fast jede Besonderheit eines Bandit-Problems gibt es ein eigenes Verfahren. Wer eines auswählen will, braucht keine weitere Liste, sondern eine Frage-Reihenfolge und eine Antwort darauf, wie belastbar die Empfehlung ist. Die Demo trennt dafür drei Dinge, die leicht vermischt werden: was aus den vorigen Stücken **abgeleitet** ist, was auf **frischen** Zellen geprüft wurde und was **nicht gemessen** ist.

## Modell

* **Fünf Fragen:** Rückmeldung (sofort als Zahl, verspätet, nur als Vergleich zweier Optionen), Ziel (Ertrag während des Lernens oder nur die am Ende genannte Option), Budget (keins; Ertrag je Versuch und je Verbrauch ordnen gleich oder verschieden), Umwelt (gleich, sie springt, die Folge kann gegen das Verfahren gewählt sein), Merkmal je Runde (nein, ja). Dazu Zahl der Optionen K, der Runden T, Sprünge je 1000 Runden und, beim Merkmal, was es höchstens bringt (Simulationsgröße).
* **Nur eine verletzte Annahme** wird bedient. Zwei zugleich sind nicht gemessen: Die Regel gibt dann keine Empfehlung.
* **Zellen:** eine Zelle ist eine Welt mit festen Größen, festem Zufalls-Seed und den Kandidaten ihrer Art. **Verlust** je Verfahren ist der Pseudo-Regret bzw. der Regret im Rückblick (gezielte Folgen), der Abstand zum Orakel (Budget) oder der einfache Regret (Wahl am Ende), als Mittel und Standardfehler über die Läufe.
* **Budget-Verfahren:** die UCB-Breite ist in den Zellen von v1 gleich 1 (wie bei der ersten Messung), in den frischen Zellen 0,5 (Voreinstellung der Demo [Bandits mit Budget](https://sebastianhanisch-bandit-budget-demo.streamlit.app/)). Von der Breite hängt auch ab, welches Verfahren gewinnt: mit Breite 1 wäre in U4 bis U7 „erst erkunden“ allein bester, mit 0,5 in der v1-Zelle U1 das Quotienten-UCB.
* **Auswertregel** (unverändert aus der Datei von v1): Ein Kandidat ist **schlechter** als der beste, wenn sein Verlust um mehr als zwei Standardfehler der Differenz **und** um mehr als zehn Prozent darüber liegt; alle anderen sind „unter den besten“ (Sieger-Menge). **Treffer:** Die Empfehlung enthält mindestens eines davon. **Vorn:** sie enthält alle. **Streng:** jedes empfohlene ist darunter. **Maßstab:** „immer Thompson“ und „immer UCB1“ auf den Zellen, in denen ein solcher Kandidat gemessen wurde.

## Die Regeln

v1 wurde vor ihrem ersten Lauf mit SHA-256 `2301a68a408a67014fb76b38b9edf26570b75c5955dccf27d78695b9b543a316` festgehalten (`regeln/messreihe_06_regel.py`). v2 ist **nachträglich** aus den Fehlschlägen von v1 und den READMEs der gebauten Stücke abgeleitet und vor dem ersten Lauf der frischen Zellen festgehalten (`bvw_regel_v2.py`, Summe und Zeit in `regeln/pruefsumme_v2.txt`).

| Verletzte Annahme | v1 (eingefroren) | v2 (nachträglich) |
|---|---|---|
| keine | Gierig bei K ≤ 3 und T ≤ 40; Thompson ab T = 100 | Gierig bei K ≤ 3 und T von 5 bis 40; Thompson ab T = 100 bei K ≤ 16 (gemessen bis K = 6, bis 16 fortgeschrieben) |
| Rückmeldung verspätet | Thompson | Thompson |
| nur Vergleiche | ab K = 8 Interleaved Filter 2, sonst Duell-UCB | ebenso |
| nur die Wahl am Ende | ab K = 32 Successive Rejects oder Thompson, sonst UCB1 oder Thompson (bester Mittelwert) | ebenso |
| Budget, gleiche Rangfolge | naives UCB1 | naives UCB1 oder erst erkunden |
| Budget, Rangfolgen verschieden | Quotienten-UCB oder erst erkunden | ebenso |
| die Welt springt | bis 1 Sprung je 1000 Runden Neustart nach Erkennung, sonst UCB1 | bis 1 Neustart (Toleranz: halbe Lücke zwischen bester und zweitbester Option), ab 3 UCB1, dazwischen nichts |
| gezielte Folge | EXP3 | EXP3 (mit Garantie) oder Thompson (nur gemessen, und nur gegen Folgen, die auf UCB1 zielen) |
| Merkmal je Runde | unter 171 ignorieren; sonst passendes LinUCB, sonst Zerlegung | Schwelle 47 (bis zwei Merkmale) bzw. 176 (fünf); unbekannte Frequenz: Kreis(1,2) oder Zerlegung. Für fünf Merkmale ist hier nichts gemessen: die App gibt dann keine Empfehlung |

Die Schwellen 47 und 176 sind die Mehrkosten von LinUCB in der Demo [Kontextuelle Bandits](https://sebastianhanisch-kontext-bandit-demo.streamlit.app/) bei T = 10 000; die frischen Zellen hier haben T = 5 000 und zwei Merkmale.

**Grenzen einzelner Zeilen.** Die Gierig-Grenzen stammen aus [Das Optimum rechnen](https://sebastianhanisch-bandit-optimum-demo.streamlit.app/) und gelten im Mittel über ein flaches Vorwissen Beta(1,1); bei anderem Vorwissen oder mehr Optionen verschieben sie sich. Beim Sprung-Fall nennt [Die Welt ändert sich](https://sebastianhanisch-bandit-wandel-demo.streamlit.app/) Grenzen, die hier nicht gemessen sind: Der Detektor prüft nur die gewählte Option (ein Sprung bei einer anderen kann lange unbemerkt bleiben), bei 1, 3 und 10 Sprüngen liegt von den dort geprüften Toleranzen nur die halbe Lücke klar vor dem besten Verfahren ohne Vergessen, und allmähliche Drift deckt die Regel nicht ab. Die festgehaltene Datei `bvw_regel_v2.py` nennt die Toleranz „halbe Sprunggröße“; gerechnet ist δ = 0,1, die halbe Lücke, und so zeigt es die App.

## Befunde

Alle Zahlen stehen in `tests/test_claims.py` und sind mit denselben Funktionen gerechnet wie die App.

| Frage | Ergebnis | Test |
|---|---|---|
| Frische Zellen (27): wer trifft? | **v2** 26 Treffer (vorn 20, streng 19), **v1** 22 (vorn 14, streng 19). Zusätzliche Treffer: G5, U6, C5 (zweites Verfahren), C6 (Schwelle). Streng: C6 kommt dazu, U7 fällt weg. Die 6 zusätzlichen „vorn“ kommen alle von zweiten Nennungen. | `test_zaehlungen_der_frischen_zellen`, `test_woher_der_zugewinn_von_v2_kommt` |
| Zellen von v1 (24) | v1 22 Treffer (vorn 15, streng 18). v2 24 (vorn 17, streng 18) – **keine Prüfung**, v2 wurde danach geändert. | `test_zaehlungen_der_alten_zellen` |
| Immer dasselbe Verfahren? | Auf den frischen Zellen ist Thompson in 9 von 20, UCB1 in 4 von 24 unter den besten (v2 auf denselben Zellen: 19 bzw. 23). Über beide Sätze: Thompson 17 von 38; gezählt sind auch „Thompson, bester Mittelwert“ und „Kontext ignorieren“ (Thompson ohne Merkmal). UCB1 enthält drei Folgen, die gegen UCB1 gebaut sind; ohne sie 4 von 21. | `test_massstaebe` |
| Hängt es am Zufall? | Neun Zufalls-Seeds: v2 26 bis 27 Treffer, v1 jedes Mal 22; streng v2 18 bis 20, v1 19 bis 21. Auf den Zellen von v1 schwankt v1 zwischen 21 und 22. „19 gegen 19“ ist der Seed der Tabelle. | `test_zufallsseeds` |
| Wo verfehlt v2? | Eine frische Zelle: Merkmal mit kleinem Gewinn (39). v2 sagt „ignorieren“, weil der Gewinn unter 47 liegt; LinUCB ist trotzdem besser (bei 8 von 9 Zufalls-Seeds ein Fehlschlag). Die Schwelle stammt von anderem T. | `test_die_eine_verfehlte_zelle` |
| Wo verfehlt v1? | Fünf frische Zellen: Gezielte Folge (Mischung, 2 Optionen: Thompson vor EXP3), Budget mit gleicher Rangfolge (erst erkunden vor naivem UCB1), Merkmal mit unbekannter Frequenz (Kreis(1,2) weit vor Zerlegung) und zweimal mit kleinem Gewinn (81 und 39). | `test_wo_v1_verfehlt` |
| Wo ist die Empfehlung nur die halbe Wahrheit? | Bei „nur die Wahl am Ende“ ist Successive Rejects in allen sechs Zellen unter den besten (bei 8 von 9 Zufalls-Seeds), auch bei K < 32, wo beide Regeln es nicht nennen. Bei Budgets mit verschiedener Rangfolge ist in der Zelle U4 nur „erst erkunden“ gut, das Quotienten-UCB nicht (bei 7 von 9 Zufalls-Seeds). | `test_successive_rejects_in_den_endzellen` |
| Kreis(1,2) gegen Zerlegung | Bei zwei Schwingungen je Tag (s = 0,2) 92 gegen 253: Kreis(1,2) enthält dort die wahre Frequenz. Bei drei Schwingungen sind beide gleich gut (295 und 296). | `test_kreis12_gegen_zerlegung` |

## Nur den Besten finden

Wenn nach T Versuchen nur eine Option genannt wird und der Ertrag unterwegs nicht zählt, ist das Maß die **Fehlerwahrscheinlichkeit** (Anteil der Läufe, in denen die falsche genannt wird). Gerechnet: gleichverteilt, Sequential Halving (zwei Fassungen), Successive Rejects, UCB1 (drei Nennregeln) und Thompson; Familien „eine Beste, alle anderen gleich“, „ein naher Konkurrent“ und die Ladestationen (zusammen 203 Zellen, K = 2 bis 16, 10 bis 1 000 Versuche je Option) sowie 32 bis 128 Optionen (30 Zellen, bis 200 Versuche je Option). „Besser“ heißt: mehr als zwei Standardfehler der Differenz **und** mindestens 0,02. Je Zelle ein Zufalls-Seed.

**Sequential Halving** gibt je Runde jeder verbliebenen Option gleich viele Züge und lässt die schwächere Hälfte ausscheiden. Entweder wertet die Ausscheidung nur die Züge der Runde (**ohne frühere Runden**, sie werden verworfen; so heißt „Sequential Halving“ auch in den Zellen der Regelprüfung) oder **alle Züge** der Option.

| Vergleich | bis 16 Optionen (203 Zellen): besser / gleich / schlechter | 32 bis 128 Optionen (30 Zellen) |
|---|---|---|
| UCB1 (bester Mittelwert) gegen gleichverteilt | 101 / 102 / 0 | 25 / 5 / 0 |
| Sequential Halving ohne frühere Runden gegen UCB1 | 0 / 117 / 86 | 11 / 9 / 10 |
| Sequential Halving mit allen Zügen gegen UCB1 | 16 / 165 / 22 | 18 / 3 / 9 |
| Successive Rejects gegen UCB1 | 23 / 172 / 8 | 24 / 6 / 0 |
| Thompson (bester Mittelwert) gegen UCB1 | 41 / 154 / 8 | 21 / 9 / 0 |
| UCB1, nach Zuganteilen genannt, gegen gleichverteilt | 0 / 0 / 203 | 0 / 1 / 29 |
| UCB1 meistgezogen gegen UCB1 bester Mittelwert | 0 / 203 / 0 | 0 / 30 / 0 |

* Wer UCB1 ohnehin laufen hat, kann am Ende den Arm mit dem besten Mittelwert nennen: in keiner der 233 Zellen schlechter als gleichverteiltes Testen.
* **Die Nennregel ist entscheidend.** Eine nach den Zuganteilen gewürfelte Option ist fast überall schlechter als gleichverteilt.
* **Sequential Halving:** die Fassung mit allen Zügen ist in 102 der 233 Zellen besser als die ohne frühere Runden und in keiner schlechter. Schlechter als gleichverteilt ist sie in 1 Zelle, die ohne frühere Runden in 10 (überwiegend bei drei Optionen). Bis 16 Optionen liegt ohne frühere Runden keine Zelle vor UCB1, mit allen Zügen sind es 16 (22 dahinter).
* **Successive Rejects und Thompson** sind bis 16 Optionen meist gleichauf mit UCB1, mit vielen Optionen meist besser.
* **Bei zwei Optionen** unterscheiden sich gleichverteilt, Sequential Halving, Successive Rejects und UCB1 in keiner der 21 Zellen; Thompson ist in 2 davon schlechter (mit dem Zufalls-Seed des Gitters).
* **Kumulierter Regret sagt die Wahl am Ende nicht voraus:** 128 Optionen, Abstand 0,2, 100 Versuche je Option: Sequential Halving hat weniger Regret unterwegs als UCB1 (2 217 bzw. mit allen Zügen 2 212 gegen 2 494) und nennt doch viel öfter die falsche Option (0,103 bzw. 0,089 gegen 0,003).

In den sechs Zellen „nur die Wahl am Ende“ der Regelprüfung ist nur die Fassung ohne frühere Runden Kandidat (so festgehalten). Mit allen Zügen läge Sequential Halving in E5 und E6 zusätzlich unter den besten; Treffer und strenge Zählung beider Regeln blieben gleich, „vorn“ sänke bei beiden um eins (E6).

## Ehrliche Grenzen

* **Nur eine verletzte Annahme.** Kombinationen sind nicht gemessen.
* **Keine unabhängige Prüfung der Regel.** Regel und Zellen stammen aus derselben Reihe: gleiche Art von Simulatoren und Instanzfamilien. „Frisch“ heißt: neue Zufalls-Seeds, teils neue Parameter. Einige Zellen wiederholen bekannte Fälle: E5 und E6 sind Punkte aus „Nur den Besten finden“, S5 hat eine bekannte exakte Antwort, C5 und C8 nutzen Welten aus [Wenn das Modell nicht passt](https://sebastianhanisch-kontext-modellfehler-demo.streamlit.app/), C6 und C7 liegen beiderseits der geänderten Schwelle. Gewählt hat die Zellen, wer die Fehlschläge von v1 kannte; sie enthalten gezielt die bekannten Schwachstellen.
* **Gezielte Folgen nur gegen UCB1.** Alle Folgen dieser Art (auch die fünf Zellen G1 bis G5) zielen auf UCB1. Gegen Thompson gerichtete Folgen sind nicht gemessen; „Thompson (nur gemessen)“ sagt darüber nichts.
* **v2 ist nachträglich.** Ihre Trefferzahl ist auf den frischen Zellen gemessen, aber der Zuschnitt der Änderungen nicht unabhängig geprüft; streng gezählt ist v2 nicht besser als v1.
* **„Trifft“ ist mild:** mindestens eines der genannten Verfahren ist gut.
* **Sieger-Menge hängt an zwei Schwellen** (zwei Standardfehler, zehn Prozent); mit anderen Schwellen zählt man anders. Das ist nicht untersucht.
* **Größen, die man nicht kennt:** was ein Merkmal höchstens bringt, ist in der Simulation bekannt, sonst nicht. Ob die Folge „gezielt“ ist, weiß man selten.
* **Verspätete Rückmeldung bei kurzem Horizont:** Die Demo [Spät kommt die Antwort](https://sebastianhanisch-bandit-verzoegerung-demo.streamlit.app/) findet Thompson dort nicht immer vorn; die vier Zellen hier (T von 1 500 bis 4 000) decken das nicht ab.
* **Modelle:** Erträge 0 oder 1, Budget mit Beta-verteiltem Verbrauch, Duelle nach Bradley-Terry, Tagesmuster als Kosinus, fünf Stationen beim Merkmal. Rechenzeiten sind kein Kriterium.
* **Eigene Entwürfe ohne Satz:** Neustart nach Erkennung, Quotienten-UCB, Duell-UCB, UCB1 mit Voraus-Zählung.
* **Unterschied zur ersten Messung:** Die Zellen sind mit eigener, zählerbasierter Zufallsquelle neu gerechnet; Gierig bricht Gleichstände hier zufällig. Einzelne Urteile können vom ersten Lauf abweichen.

## Quellen

Die Verfahren sind in den jeweiligen Stücken beschrieben; hier nur, worauf sich das Preisschild stützt (jeweils als Aussage gelesen, Beweise nicht nachvollzogen).

* P. Auer, N. Cesa-Bianchi, P. Fischer (2002), UCB1, Satz 1.
* S. Agrawal, N. Goyal: Schranke für Thompson Sampling, Darstellung wie in [Wie nah an der Grenze?](https://sebastianhanisch-bandit-untere-schranke-demo.streamlit.app/).
* T. Lattimore, C. Szepesvári, *Bandit Algorithms*: Satz 11.2 (EXP3), Kapitel 33 (Nennen nach den Zuganteilen).
* J.-Y. Audibert, S. Bubeck, R. Munos (2010), Successive Rejects, Satz 2.
* Z. Karnin, T. Koren, O. Somekh (2013), Sequential Halving, Algorithmus 2.
* Y. Yue, J. Broder, R. Kleinberg, T. Joachims (COLT 2009), Interleaved Filter, Satz 2.
* L. Li, W. Chu, J. Langford, R. Schapire (2010), LinUCB (Algorithmus 1, ohne bewiesene Schranke).

## Verifikation

220 Tests (`tests/`): beide Regeln als reine Funktionen mit Handfällen, die Prüfsummen, die Auswertregel an einem Beispiel von Hand, die Rechenkerne gegen skalare Nachbauten, exakte Aufzählung und ein Zug-für-Zug-Nachbau beider Fassungen (Sequential Halving) und Binomialformel (gleichverteilt), Stichproben aller gespeicherten Tabellen mit denselben Funktionen, die App mit jedem Preset, jeder Antwort und jedem Regler an beiden Enden.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Oberfläche |
| `regeln/messreihe_06_regel.py` | eingefrorene Regel v1 (unverändert) mit Zellen und Auswertregel |
| `bvw_regel_v2.py` | Regel v2 mit frischen Zellen und Parametern (festgehalten, nicht mehr ändern) |
| `bvw_auswertung.py` | Regeln laden, Prüfsummen, Zählungen |
| `bvw_zellen.py` | eine Zelle rechnen |
| `bvw_stationaer.py`, `bvw_endwahl.py`, `bvw_rng.py` | eigene Kerne mit Zufallsquelle |
| `bvw_wandel.py`, `bvw_verzoegerung.py`, `bvw_gegner.py`, `bvw_budget.py`, `bvw_duell.py`, `bvw_kontext.py`, `bvw_rng_*.py` | Kopien der Rechenkerne der jeweiligen Stücke |
| `bvw_gitter.py`, `bvw_daten.py` | Gitter „Nur den Besten finden“, Tabellen lesen |
| `daten/` | vorberechnete Tabellen (`tools/bvw_tabellen.py`) |

## Bewusst nicht umgesetzt

* Kombinationen mehrerer Besonderheiten.
* Rechenzeit als Kriterium der Wahl.
* Ein eigenes Stück „Nur den Besten finden“: der Teil steht oben als Abschnitt.
* Eine Nachrechnung der allerersten Messung mit NumPy-Zufall.

## Lokal ausführen

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tabellen neu rechnen (nutzt mehrere Prozesse und braucht eine Weile): `python tools/bvw_tabellen.py alle`

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/
```

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
