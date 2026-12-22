# CLAUDE.md – Kontext für Claude (und Menschen) in diesem Repo

Diese Datei liest Claude automatisch, wenn jemand aus der Gruppe im Repo mit Claude Code oder Cowork arbeitet.
Sie fasst zusammen, worum es geht, was bereits entschieden wurde und warum, und welche Regeln gelten.
Bei Widersprüchen gilt: `experiments/JOURNAL.md` (Entscheide und Resultate) und `docs/` (Begründungen) sind die
Referenz; diese Datei ist die Kurzfassung. Antworte auf Deutsch (Schweizer Schreibweise: ss statt ß), knapp,
mit Listen statt Fliesstext, wenn es um Pläne oder Analysen geht.

## Worum es geht

Projekt im Modul **Deep Learning** (FHNW BSc Business AI, HS 2026, Dozent Yannick Suter), 30 % der Modulnote.
Aufgabe: **Koloniezählung (CFU) auf Agarplatten** – ein CNN schätzt aus dem Foto einer Petrischale die Anzahl Kolonien
(**Bildregression**: Bild → Zahl). Datensatz **AGAR** (Majchrowska et al. 2021, 18'000 Fotos, 5 Spezies, Boxen pro
Kolonie). Externer Generalisierungstest ganz am Schluss: **Makrai et al. 2023** (369 Smartphone-Fotos, 24 Spezies).

Abgabe **23.12.2026, 12:00** (vom Dozenten vom 18.12. verschoben) auf Moodle: Colab/Jupyter-Notebook mit vorgegebener Struktur und **Experimentierjournal**;
GitHub-Link erlaubt, Repo muss dann öffentlich sein. Bewertet wird nach einem 11-Punkte-Raster (Datensatzanalyse,
Splitting, Metriken, Augmentation, Loss, Baseline-Modell, eigenes Modell, Performance-Vergleich, Parameterstudien,
Fehleranalyse, Bonus Explainability) – vollständig in `docs/01_auftrag_bewertung.md`.

**Das Ziel ist nicht der beste Score**, sondern systematisches Experimentieren: Welche Faktoren beeinflussen das Zählen,
wie stark, und warum? Jedes Experiment hat eine Hypothese, jedes Resultat steht im Journal, alles ist reproduzierbar.

## Was bereits gemacht und entschieden wurde (Stand 08.12.2026)

- **Datensatz-Wechsel:** Erst Makrai (klein, frei), seit 16.10. der vollständige AGAR-Datensatz (31 GB tar) als
  Haupt- und Testdatensatz. Makrai bleibt als externer «Deployment»-Test.
- **AGAR-Befunde** (`docs/02_datensatz_agar.md`): 12'273 countable (0–300 Kolonien), 1'216 empty, 4'511 uncountable
  (Zahl −1, keine Boxen → unbrauchbar). Subsets bright/dark/vague (DSLR, ~3500×4000) und lower-res (2048², Industriekamera).
  Koloniezahl stark rechtsschief (Median 13–18). Kolonien klein (Median 1.9–4.3 % der Bildbreite) → Auflösung ist
  ein Kernfaktor. 438 JSONs mit falscher sample_id (Dateiname gilt). Defect/Contamination-Boxen zählen nicht.
- **Leakage-Befund (wichtigste Erkenntnis):** Dieselbe Petrischale wurde oft mehrfach fotografiert (gedreht, andere
  Beleuchtung, zweite Kamera). Steht nirgends in den Daten – gefunden über die Kolonie-Geometrie
  (`scripts/find_duplicates.py`, Schwellen gegen Null-Verteilung validiert, visuell bestätigt). 955 Paare,
  1'407 Bilder, 648 Schalen-Gruppen. **9 % der offiziellen Val-Bilder haben ein Trainingsfoto derselben Schale.**
- **Zwei Splits** (`docs/03_split_strategie.md`, Reports in `data/splits/`):
  `official_v1` = 1:1 wie im Paper (nur für Vergleichs-Experiment E01; hat Leakage, kein Testset),
  `grouped_v1` = Hauptprotokoll: Test = offizielles Val ohne geleakte Schalen; Train/Val = offizielles Train 85/15
  nach Schalen-Gruppen, stratifiziert nach Subset × Spezies × Dichteklasse; leere Platten dazu; uncountable raus.
  Ergebnis: Train 8'832 / Val 1'563 / Test 3'094; lower-res 3'053 / 621 / 1'012. Verteilungen geprüft (Chi², KS).
- **Hauptdaten für Experimente:** lower-res-Subset (4'686 Bilder, grösste Kolonien), auf 1024 px verkleinert
  (`scripts/prepare_images.py`, bei allen identisch). dark als zweites Subset für Cross-Domain (E10/E11).
- **Modell:** vortrainiertes ResNet18 mit Regressionskopf (Baseline), eigenes SmallCNN (VGG-artig, GAP) als Vergleich.
  Ziel `log1p(Zahl)`, Loss L1, label-erhaltende Augmentation (Flips, Drehungen, Farbjitter – **keine Crops**).
  Metriken im Zähl-Raum: MAE (Haupt), RMSE, sMAPE, R², Bias, acc@3, MAE pro Dichteklasse.
- **Experimente E00–E16 gelaufen** (später E17 Batchgrösse und E18 Zählen nach Spezies, siehe Nachträge) (Configs in `configs/experiments/`, Wellen in `configs/queues/`, Training auf
  CSCS Clariden via `scripts/cscs/` und Colab): Baseline, Paper-Split, Auflösung, Augmentation, Vortraining, Kopf vs.
  Feintuning, Loss, Zielvariable, eigenes CNN, Lernrate, Subsets, Farbjitter, ResNet34/50, Dichtekarten (E14/E16).
  Wichtige Läufe mit Seeds 42/7/123 wiederholt.
- **Finaler Test durchgeführt (einmalig, abgeschlossen):** Modell vorab auf Val gewählt = `E16_density_r50`
  (Dichtekarte, ResNet50). Test-MAE 0.99 vs. Baseline `E00_baseline_cscs` 1.41 (Bootstrap-KI der Differenz
  [−0.52, −0.32]). Dateien in `experiments/final_test/`. **Testset danach nicht mehr verwenden.**
- **Cross-Domain (nur Val):** Spezialisten versagen auf der fremden Kamera (MAE 11–28); gemischtes Training (E11) hilft.
- **Protokoll:** git-basiert. Config pro Experiment (mit `hypothesis`), `cfu.train` schreibt Run-Ordner, Zeile in
  `experiments/results.csv` und Journal-Eintrag automatisch; der Mensch ergänzt die Interpretation. Smoke-Läufe
  bleiben in `results.csv`, werden aber von `cfu.analysis.results_table` ausgeblendet.
- **Infrastruktur:** CSCS (Clariden) und Colab; Branch-Modell main/dev/exp/feat/sandbox (`CONTRIBUTING.md`);
  CI-Tests mit synthetischem Mini-AGAR (`tests/`).
- **Nachtrag 15.12.2026:** Makrai-Test mit der Baseline E00 durchgeführt (Hintergrund ist der grösste Faktor, die Spezies
  nicht der Hauptgrund); Integrated Gradients mit Sanity Check als zweite Erklärmethode; alle Gruppen-Branches in `abgabe/integration`.
- **Nachtrag 16.12.2026:** Batchgrösse (E17) auf Mac Studio (3 Seeds) und MacBook gerechnet – im Bereich 16–64 kein messbarer
  Effekt; Läufe heissen `*_studio` / `*_mps`, Vergleich nur mit der Referenz vom selben Gerät.
- **Nachtrag 16.12.2026 (Makrai mit E16):** E16 auf dem Mac Studio neu trainiert (`E16_density_r50_studio`, Val 0.99 wie auf
  Clariden) und auf Makrai ausgewertet: Die Dichtekarte überträgt sich schlechter als die Baseline (sMAPE 57 % gegenüber 41–48 %,
  drei Studio-Seeds), vor allem bei 1–10 und über 225 Kolonien. Hintergrund bleibt der robusteste Faktor; der Spezies-Befund vom
  15.12. gilt nur abgeschwächt (nicht der Hauptgrund). Finale Modellwahl unverändert.
- **Nachtrag 22.12.2026:** E18 (Idee aus der Laborpraxis): Mit einem Etikett pro Spezies (`data.count_species`) zählt ein
  Modell nur *E. coli* und übergeht fremde Kolonien; nur aus Reinkulturen (`data.species_filter`) zählt es ähnlich aussehende
  Arten mit. Workflow `macstudio.yml` entfernt (öffentliches Repo), Zwischenstände nach `docs/intern/`.
- **Noch offen (Abgabe 23.12.2026, 12:00):** Runner in den Repo-Einstellungen abmelden; Repo öffentlich machen, falls der
  GitHub-Link abgegeben wird; Beiträge im README bestätigen; Abgabe auf Moodle.

## Regeln, die Claude einhalten muss

1. **Testset nicht anfassen.** `split = test` in `data/splits/grouped_v1.csv` wird nur einmal ganz am Schluss
   ausgewertet (`python -m cfu.evaluate --run <RUN> --split test --final`). Niemals Entscheide auf Test stützen, keine
   Code-Änderungen, die den Test ins Training oder in die Modellwahl ziehen.
2. **Split-Dateien nicht verändern.** Neuer Split = neue Version (`grouped_v2`) mit Report; alle Vergleiche auf derselben Version.
3. **Nichts löschen oder überschreiben**, was Resultate enthält: Run-Ordner, `results.csv`-Zeilen, Journal-Einträge.
   Korrekturen als Nachtrag. `cfu.train` verweigert abgeschlossene Run-Namen bewusst.
4. **Kein Experiment ohne Hypothese**, kein Lauf ohne Journal-Eintrag. Neue Experimente mit
   `python scripts/new_experiment.py --name E.. --base E00_baseline --set ... --why "..."` anlegen, nicht von Hand.
5. **Nur ein Faktor pro Experiment** ändern; Vergleich gegen die Baseline auf Val; Seed-Schwankung berücksichtigen.
6. **Keine Daten ins Git:** Bilder, ZIPs, Checkpoints, `configs/paths.local.yaml` bleiben draussen (.gitignore).
7. **Prinzipien der Modul-Folien** einhalten (`docs/06_prinzipien_checkliste.md`): Augmentation nur im Training und
   label-erhaltend, Normalisierung nur aus Train, bestes Checkpoint nach Val-Metrik, Early Stopping, Seeds.
8. **Branches:** nichts direkt auf `main`; Experimente auf `exp/<NAME>`, Code auf `feat/...`, PR nach `dev`.
9. Sprache im Repo: Deutsch (Code-Kommentare und Doku), Variablen/Funktionen Englisch.
10. **Das Notebook ist die Abgabe: kein Bezug auf das Bewertungsraster** (keine «Raster N», «Bewertungsraster»,
    Punkte oder Note) – weder im Markdown noch in Ausgaben (eingebettetes Journal, Config-Hypothesen). Das Notebook
    begründet inhaltlich. Das Raster steht nur intern in `docs/01_auftrag_bewertung.md`. Vor der Abgabe prüfen:
    `grep -c -E 'Raster|Bewertung' notebooks/cfu_counting.ipynb` muss 0 ergeben.

## Wo was liegt

```
configs/base.yaml, configs/experiments/E*.yaml   Standardwerte, ein Experiment pro Datei (Hypothese!)
src/cfu/                                          Paket: data (Index, Duplikate, Splits, Dataset), models, engine,
                                                  train, evaluate, tracking, metrics, analysis, explain (Grad-CAM)
scripts/                                          build_index, find_duplicates, make_splits, check_split, check_raw_data,
                                                  prepare_images, new_experiment, results_table
data/index/, data/splits/                         Index (18'000 Zeilen) und Splits mit Reports – im Git, prüfbar
experiments/JOURNAL.md, results.csv, runs/        Journal, Vergleichstabelle, Artefakte pro Lauf
notebooks/cfu_counting.ipynb                      Abgabe-Notebook entlang des Bewertungsrasters
docs/01–06                                        Auftrag, Datensatz, Split, Protokoll, Colab, Prinzipien
tests/                                            Smoke-Tests mit synthetischem Mini-AGAR (pytest -q)
```

## Typische Aufgaben – so geht's

- Experiment anlegen und starten: `scripts/new_experiment.py` → `python -m cfu.train --config <NAME>` (Colab).
- Pipeline ohne GPU prüfen: `python -m cfu.train --config E00_baseline --smoke`; Tests: `pytest -q`.
- Split nachprüfen: `python scripts/check_split.py` oder `--image <id>`; lokale Rohdaten prüfen: `scripts/check_raw_data.py`.
- Resultate vergleichen: `python scripts/results_table.py` (→ `experiments/RESULTS.md`), `cfu.analysis` im Notebook.
- Andere Subsets/externe Daten auswerten: `python -m cfu.evaluate --run <RUN> --subsets dark --prepared agar_dark_1024`,
  `--external makrai`.
- Pfade: `configs/paths.local.yaml` (Vorlage `paths.example.yaml`) oder Umgebungsvariablen `CFU_*_ROOT`.

## Hintergrund zu den wichtigsten Entscheiden (für «warum»-Fragen)

- *Warum Regression statt Detektion wie im Paper?* Colab-Budget und Modulziel (Faktoren testen, nicht Bestwert);
  Detektion auf Kacheln wäre 10× teurer. Detektion/Dichtekarten bleiben mögliche Erweiterung.
- *Warum nicht einfach die offiziellen Listen?* Kein Testset (Paper nutzte Val als Test) und 9 % Leakage durch
  Mehrfach-Fotos. Die Listen bleiben Basis (Vergleichbarkeit), werden aber gruppiert bereinigt.
- *Warum log1p als Ziel?* Koloniezahl rechtsschief (Median 13, max 300); log stabilisiert und macht den Fehler relativ.
  E07 prüft die Alternative.
- *Warum keine Crops bei der Augmentation?* Ein Crop schneidet Kolonien ab und macht das Label (die Zahl) falsch.
- *Warum 1024 px statt Originale?* Eingabe ist 224–512 px; bei 1024 px bleibt eine Kolonie ~45 px gross. Originale
  (2–3 MB) würden Drive/Colab sprengen und die Daten-Dekodierung pro Epoche 3–4× verteuern.
- *Warum lower-res als Hauptsubset?* Grösste Kolonien relativ zum Bild, quadratische Bilder, 0.9 GB bei 1024 px.
