# Split-Strategie: warum zwei Splits

Prinzipien (Folien Woche 3, «Sauber splitten»): stratifizieren, **Gruppen beachten**, Duplikate entfernen,
Vorverarbeitung nur auf Train fitten, Split fixieren. Und: Train = lernen, Val = entscheiden, Test = einmal berichten.

## Ausgangslage: die offiziellen Listen

- `training_lists/*.txt`: Train/Val ≈ 75/25 pro Subset, **zufällig** über Bilder, nur countable.
- Kein Testset – im Paper diente Val zugleich als Test.
- Die Autoren haben dieselbe Petrischale oft mehrfach fotografiert (Drehung, andere Beleuchtung, zweite Kamera).
  Das steht nirgends in den Annotationen. Wir haben es über die **Kolonie-Geometrie** gefunden:

  > Signatur eines Bildes = sortierte paarweise Abstände aller Kolonie-Mittelpunkte, geteilt durch den grössten Abstand.
  > Invariant gegenüber Drehung, Verschiebung, Skalierung. Zwei Bilder mit gleicher Spezies-Menge und gleicher
  > Koloniezahl n ≥ 4, deren Signaturen sich im Mittel um < 0.01 (n ≤ 20) bzw. < 0.002 (n > 20) unterscheiden,
  > zeigen dieselbe Schale.

  Validierung: Null-Verteilung aus Zufallspaaren gleicher Zahl, aber verschiedener Spezies (sicher verschiedene
  Schalen): 0 % unter den Schwellen (`data/index/duplicate_null_check.csv`). Drei Paare visuell geprüft:
  identisches Kolonie-Muster und derselbe Aufdruck auf der Schale (z.B. 4626 Train ↔ 7290 Val, gedreht).

- Ergebnis: 955 sichere Paare, 1'407 Bilder, 648 Schalen-Gruppen (Grössen 2 bis 8).
  **278 der 3'067 offiziellen Val-Bilder (9 %) haben ein Foto derselben Schale im Train.**
  Ein Netz kann solche Schalen *wiedererkennen* statt *zählen* → Val-Fehler zu optimistisch.

## Split 1: `official_v1.csv` – 1:1 wie im Paper

Genau die offiziellen Listen (train/val), alles andere `unused`. Zweck: Experiment **E01** – gleiches Modell wie die
Baseline, aber Paper-Protokoll. Damit (a) ein direkter Bezug zum Paper gezeigt werden kann und (b) der Leakage-Effekt
messbar wird: `cfu.analysis.leakage_effect` vergleicht den Val-Fehler für Bilder, deren Schale im Train vorkommt, mit
den übrigen.

## Split 2: `grouped_v1.csv` – Hauptprotokoll

1. **Test = offizielle Val-Liste**, bereinigt: Schalen-Gruppen, die offiziellen Train und Val überspannen, verlassen
   den Test (sie gehen als Ganzes in den Train/Val-Pool). Der Test bleibt damit eine Teilmenge des Paper-Val-Sets –
   vergleichbar, aber ohne Leakage – und wird nur einmal am Schluss ausgewertet.
2. **Train/Val = offizielle Train-Liste**, 85/15 nach **Schalen-Gruppen** (kein Foto derselben Schale in zwei Splits),
   stratifiziert nach Subset × Spezies × Dichteklasse (Gruppe wird ihrem häufigsten Stratum zugeordnet, Gruppen in
   zufälliger Reihenfolge (Seed 42) auf Val verteilt, bis das 15-%-Kontingent des Stratums voll ist).
3. **Leere Platten** (Zahl 0, nicht in den Listen) werden mit denselben Regeln verteilt (~25 % Test, Rest 85/15).
4. **uncountable** (Zahl -1) ist `unused`.

Ergebnis `grouped_v1` (Seed 42): Train 8'832 · Val 1'563 · Test 3'094 (unused 4'511 uncountable); im Hauptsubset
lower-res: Train 3'053 · Val 621 · Test 1'012. 278 Bilder haben den Test wegen Schalen-Duplikaten verlassen.
Spezies- und Dichteklassen-Anteile stimmen über die Splits auf 1–2 Prozentpunkte überein; die KS-Distanz der
Koloniezahl Train vs. Test beträgt 0.04 (vernachlässigbar, bei n > 3'000 trotzdem «signifikant» – Effektgrösse zählt).

Prüfung (`scripts/check_split.py`, läuft bei jedem `make_splits`): keine Gruppe in zwei Splits, keine uncountable,
Test nur aus offiziellem Val (+ leere Platten); Chi²-Test Spezies × Split und KS-Test der Koloniezahl Train vs.
Val/Test (gesamt und pro Subset). Zahlen und Grafiken: `data/splits/grouped_v1_report.md`.

## Was das für Experimente heisst

- Alle Faktor-Experimente (E00, E02–E11) laufen auf `grouped_v1` und werden auf **Val** verglichen.
- E01 läuft auf `official_v1`; sein Val-Wert ist der «Paper-Wert».
- Der finale Test (bestes Modell nach Val) wird einmal auf `grouped_v1/test` gemessen; zusätzlich Cross-Domain
  (anderes Subset) und extern (Makrai).
- Ein neuer Split bekommt eine neue Version (`grouped_v2`), nie dieselbe Datei ändern.
