# deepLearning-cfu-counting

**Koloniezählung (CFU) auf Agarplatten mit Deep Learning** – Projekt im Modul Deep Learning, FHNW BSc Business AI, HS 2026.
Ein Faltungsnetz schätzt aus dem Foto einer Petrischale die Anzahl Kolonien (Bildregression). Datensatz: **AGAR**
(Majchrowska et al. 2021, 18'000 Bilder). Ein externer Test mit Makrai et al. 2023 war geplant, wurde aber nicht
durchgeführt (Begründung im Notebook, Teil 12).

Abgabe: **18.12.2026, 12:00** (Moodle) – Notebook mit Experimentierjournal, Repo-Link reicht (Repo dann öffentlich stellen).

## Worum es geht

Das Ziel ist nicht die beste Genauigkeit, sondern **systematisches Experimentieren**: Welche Faktoren (Auflösung,
Augmentation, Vortraining, Loss, Zielvariable, Lernrate, Modellgrösse, Subset) beeinflussen das Zählen wie stark –
und warum? Jedes Experiment hat eine Hypothese, jede Zahl ist reproduzierbar, jedes Resultat steht im Journal.

## Ergebnis in Kürze

- **Bestes Modell:** Dichtekarten-Netz mit ResNet50-Encoder (`E16_density_r50`, Seed 42, vor dem Test auf Val gewählt).
- **Einmaliger Test** (1'012 lower-res-Bilder, `experiments/final_test/`): MAE **0.99** Kolonien, ResNet18-Baseline 1.41
  (Differenz −0.42, 95 %-KI −0.52 bis −0.32).
- **Val, Mittel über drei Seeds:** Baseline 1.50 · Dichtekarte ResNet18 1.20 · Dichtekarte ResNet50 1.16 (Seeds 0.99–1.48).
- Alle Experimente, Hypothesen und Interpretationen: `notebooks/cfu_counting.ipynb` und `experiments/JOURNAL.md`.

## Schnellstart für Gruppenmitglieder

```bash
git clone https://github.com/Jerycodes/deepLearning-cfu-counting.git
cd deepLearning-cfu-counting
pip install -e ".[train,stats]"          # lokal; in Colab: siehe docs/05_colab_workflow.md
cp configs/paths.example.yaml configs/paths.local.yaml   # eigene Pfade eintragen (nicht im Git)
```

Index und Splits liegen bereits im Repo (`data/index/`, `data/splits/`). Die Trainingsbilder (verkleinert auf 1024 px)
erzeugt jede/r aus der eigenen AGAR-Kopie – deterministisch, also bei allen identisch:

```bash
python scripts/check_raw_data.py                                    # ist die lokale AGAR-Kopie vollständig?
python scripts/prepare_images.py --subsets lowres --max-side 1024   # -> prepared_root/agar_lowres_1024 (+ .zip, 0.9 GB)
```

Wer keine Rohdaten hat, nimmt das fertige ZIP `agar_lowres_1024.zip` per Link (siehe `docs/05_colab_workflow.md`).
Für Colab legt jede/r das ZIP in das eigene Google Drive (`MyDrive/dl_projekt/data/`) oder trägt einen Link ein.

Ein Experiment durchführen:

```bash
python scripts/new_experiment.py --name E12_rot180 --base E00_baseline \
    --set data.augment_params.rotate_deg=180 --author <Name> \
    --why "Beliebige Drehung ist label-erhaltend (Platte rund) und sollte Overfitting weiter senken."
python -m cfu.train --config E12_rot180            # trainiert, schreibt Run-Ordner, results.csv und Journal-Eintrag
# -> Interpretation in experiments/JOURNAL.md ergänzen, dann:
git add configs experiments && git commit -m "E12: Drehung 180° – MAE 2.9 (Baseline 3.1)" && git push
```

## Branches

`main` = abgabefähig (nur per Pull Request) · `dev` = Integration · `exp/E03_no_augment` = ein Branch pro Experiment ·
`feat/...` = Code · `<name>/sandbox` = Spielplatz. Details und Ablauf: `CONTRIBUTING.md`.

## Aufbau des Repos

```
configs/            base.yaml (Standardwerte) + experiments/E*.yaml (eine Datei pro Experiment, mit Hypothese)
src/cfu/            Python-Paket: Daten, Modelle, Training, Auswertung, Tracking, Fehleranalyse, Grad-CAM
scripts/            Datenpipeline (Index, Duplikate, Splits, Bilder) und Experiment-Werkzeuge
data/index/         AGAR-Index (eine Zeile pro Bild, alle Metadaten, Schalen-Gruppen) – im Git
data/splits/        Split-Dateien + Reports mit Statistik – im Git, FIX für alle Experimente
data/raw|prepared/  Rohdaten / verkleinerte Bilder – NICHT im Git (Pfade in configs/paths.local.yaml)
experiments/        JOURNAL.md, results.csv, runs/<NAME>/ (Config, Lernkurven, Vorhersagen), final_test/
notebooks/          cfu_counting.ipynb – Abgabe-Notebook (Colab), Struktur = Bewertungsraster
docs/               Auftrag & Bewertung, Datensatz, Split-Strategie, Experiment-Protokoll, Colab, Prinzipien-Checkliste
tests/              Smoke-Tests mit synthetischem Mini-AGAR (laufen auf CPU in ~1 min)
```

## Datenpipeline (einmalig mit Rohdaten – Ergebnis liegt im Repo)

```bash
python scripts/check_raw_data.py     # lokale AGAR-Kopie vollständig? (Entpacken des 31-GB-tar bricht gern ab)
python scripts/build_index.py        # Rohdaten -> data/index/agar_index.csv (+ Boxen)
python scripts/find_duplicates.py    # Mehrfach-Fotos derselben Schale -> dish_group
python scripts/make_splits.py        # official_v1 (1:1 Paper) + grouped_v1 (Hauptprotokoll) + Reports
python scripts/prepare_images.py --subsets lowres --max-side 1024   # -> ZIP zum Teilen (Drive-Link oder GitHub-Release)
python scripts/check_split.py        # jede/r kann den Split prüfen, auch ohne Rohdaten
```

Warum zwei Splits, und warum nicht einfach die offiziellen Listen: siehe `docs/03_split_strategie.md` –
kurz: die offiziellen Listen haben kein Testset und 9 % der Val-Bilder zeigen eine Schale, die auch im Train ist.

## Spielregeln (aus den Modul-Folien)

- Train = lernen, Val = entscheiden, **Test = einmal berichten** (`cfu.evaluate --split test --final`, erst ganz am Schluss).
- Fotos derselben Schale nie über Splits verteilen; Split ist fixiert (CSV im Repo); Seeds gesetzt.
- Augmentation nur im Training und nur label-erhaltend (keine Crops beim Zählen!).
- Normalisierung nur aus Trainingsdaten; bestes Checkpoint nach Val-Metrik; Early Stopping; Lernkurven anschauen.
- Kein Lauf ohne Journal-Eintrag. Kein Experiment ohne Hypothese.

## Team

| Name | GitHub | Rolle |
|---|---|---|
| Jeremy Nathan | @Jerycodes | Daten, Repo, Baseline |
| Josip Jukic | @JJukic | Experimente, Auswertung |
| Katharina Hagen | | Colab-Vergleiche E02/E08, Grad-CAM |
| Stirling Mullholand | | |

## Lizenz / Daten

- AGAR: CC BY-NC 2.0 (NeuroSYS, https://agar.neurosys.com) – nicht kommerziell, Zitat: Majchrowska et al., *AGAR: a microbial colony dataset for deep learning detection*, arXiv:2108.01234 (2021).
- Makrai et al. 2023: figshare 10.6084/m9.figshare.22022540.v3.
- Code: Lizenz noch festzulegen (Vorschlag MIT).
