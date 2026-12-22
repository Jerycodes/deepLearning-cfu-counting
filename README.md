<div align="center">

# 🧫 Koloniezählung auf Agarplatten mit Deep Learning

**Ein CNN schätzt aus dem Foto einer Petrischale die Anzahl Kolonien (CFU) – systematisch untersucht, reproduzierbar dokumentiert.**

Projekt im Modul *Deep Learning* · FHNW BSc Business Artificial Intelligence · HS 2026

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)
![Datensatz](https://img.shields.io/badge/Datensatz-AGAR%20(18'000%20Bilder)-2E8B57)
![Aufgabe](https://img.shields.io/badge/Aufgabe-Bildregression-6A5ACD)
![Training](https://img.shields.io/badge/Training-CSCS%20Clariden%20%C2%B7%20Colab-555555)
![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)

[**Notebook**](notebooks/cfu_counting.ipynb) · [**Journal**](experiments/JOURNAL.md) · [**Resultate**](experiments/RESULTS.md) · [**Doku**](docs/) · [**Team**](#-team)

</div>

---

## 📊 Ergebnis auf einen Blick

<table>
<tr>
<td align="center" width="25%"><h2>0.99</h2><b>Test-MAE</b><br><sub>Kolonien pro Platte · finales Modell</sub></td>
<td align="center" width="25%"><h2>1.41</h2><b>Baseline-MAE</b><br><sub>ResNet18-Regression</sub></td>
<td align="center" width="25%"><h2>−0.42</h2><b>Verbesserung</b><br><sub>95 %-KI −0.52 bis −0.32</sub></td>
<td align="center" width="25%"><h2>96.7 %</h2><b>«praktisch korrekt»</b><br><sub>Fehler ≤ 3 Kolonien bzw. ≤ 10 %</sub></td>
</tr>
</table>

- **Finales Modell:** Dichtekarten-Netz mit ResNet50-Encoder (`E16_density_r50`), vor dem Test nur anhand von Val gewählt.
- **Einmaliger Test** auf 1'012 ungesehenen Bildern (`experiments/final_test/`). Test und Val liegen in ähnlicher Grössenordnung; das allein beweist keine Abwesenheit von Selektionsbias.
- **Grenzen:** gilt für die Kamera, auf der trainiert wurde; sehr dichte Platten (> 100 Kolonien) werden unterzählt. Auf Handyfotos aus einem
  anderen Labor (Makrai et al. 2023) steigt der relative Fehler der Baseline von 12–15 % auf 41–55 % (vier Läufe) – vor allem wegen des
  Hintergrunds, nicht in erster Linie wegen neuer Spezies. Das Dichtekarten-Modell überträgt sich dort noch schlechter (57 %) und meldet bei
  manchen Platten mit wenigen Kolonien null. Details im Notebook, Teil 12.
- **Zählen nach Spezies (E18, Idee aus der Laborpraxis):** Mit einem Etikett pro Spezies zählt ein Modell nur *E. coli* und übergeht
  fremde Kolonien, auch auf Mischplatten. Ein Modell nur aus *E.-coli*-Reinkulturen zählt dagegen ähnlich aussehende Arten mit
  (*P. aeruginosa* zu 77 %) – kein Schutz gegen Kontamination. Details im Notebook, Teil 11.

<p align="center">
  <img src="experiments/runs/E16_density_r50/plots/pred_vs_true.png" width="420" alt="Vorhersage vs. Wahrheit, E16 (Validierung)">
  <img src="experiments/runs/E16_density_r50/plots/learning_curves.png" width="420" alt="Lernkurven E16">
</p>

### 🔬 Wohin schaut das Netz?

<p align="center"><img src="experiments/gradcam/gradcam_E00_E16.png" width="860" alt="Grad-CAM der Baseline (oben) und Dichtekarte von E16 (unten) auf vier schwierigen Val-Bildern"></p>

**Oben:** Grad-CAM der ResNet18-Baseline – breite Aktivierung über die Schale, dazu ein fester Hotspot oben rechts *ausserhalb*
der Schale. **Unten:** Die Dichtekarte des finalen Modells – jede Kolonie ein eigener Fleck, Rand und Hintergrund bleiben leer.
So sieht man, *wo* das Modell zählt, nicht nur *wie viel*. Integrated Gradients zeigt zusätzlich, dass auch die Baseline auf die
Kolonien schaut – Grad-CAM ist dafür zu grob (Notebook, Teil 13).

---

## 🎯 Worum es geht

Das Ziel ist nicht die beste Genauigkeit, sondern **systematisches Experimentieren**: Welche Faktoren beeinflussen das Zählen wie
stark – und warum? Jedes Experiment hat eine Hypothese, jede Zahl ist reproduzierbar, jedes Resultat steht im Journal.

<table>
<tr>
<td width="33%" valign="top">

### 🔍 Daten
**AGAR** (Majchrowska et al. 2021): 18'000 Fotos, 5 Spezies, Box pro Kolonie. Hauptsubset *lower-res*, Cross-Domain mit *dark*.

</td>
<td width="33%" valign="top">

### 🧩 Split ohne Leakage
Dieselbe Schale wurde oft mehrfach fotografiert. Gefunden über die Kolonie-Geometrie → **gruppierter, stratifizierter Split** `grouped_v1`.

</td>
<td width="33%" valign="top">

### 🧠 Modelle
ResNet18-Baseline, eigenes **SmallCNN** und ein eigenes **Dichtekarten-Netz**, das lokal «hier ist eine Kolonie» lernt.

</td>
</tr>
<tr>
<td valign="top">

### 🧪 Experimente
E00–E16: Auflösung, Augmentation, Vortraining, Loss, Zielvariable, Lernrate, Backbone, Subsets – gezielte Faktorvergleiche und gesonderte Modellvergleiche, mehrere Seeds. Batchgrösse (E17) auf zwei Apple-GPUs mit eigener Referenz. Zählen nach Spezies (E18, Idee aus der Laborpraxis).

</td>
<td valign="top">

### 🩺 Fehleranalyse
Fehler nach Dichte und Spezies, geprüfte Fehlerbilder, Hypothesen aus der Laborpraxis, **Grad-CAM, Integrated Gradients (mit Sanity Check) und Occlusion** zur Frage: *Wohin schaut das Netz?*

</td>
<td valign="top">

### 🌍 Generalisierung
Einmaliger Test, Cross-Domain zwischen zwei Kameras, gemischtes Training und externer Test mit Handyfotos (Makrai).

</td>
</tr>
</table>

---

## 🗂️ Navigation

| | Inhalt | Wo |
|---|---|---|
| 📓 | **Abgabe-Notebook** – Daten → Split → Modelle → Experimente → Fehler → Generalisierung → Fazit | [`notebooks/cfu_counting.ipynb`](notebooks/cfu_counting.ipynb) |
| 📒 | **Experimentierjournal** – Hypothese, Setup, Resultat und Interpretation pro Lauf | [`experiments/JOURNAL.md`](experiments/JOURNAL.md) |
| 📈 | **Resultate** – alle Läufe, Seed-Streuung, andere Protokolle | [`experiments/RESULTS.md`](experiments/RESULTS.md) |
| 🔬 | **Erweiterte Erklärungen** – Methodenvergleich, Untergruppen und Schalen-Bootstrap | [`experiments/extended_bonus/`](experiments/extended_bonus/) |
| 📁 | **Läufe** – Config, Lernkurven, Vorhersagen, HTML-Report pro Lauf | [`experiments/runs/`](experiments/runs/) |
| 📚 | **Hintergrund** – Datensatz, Split-Strategie, Protokoll, Infrastruktur | [`docs/`](docs/) |

---

## 🚀 Schnellstart

```bash
git clone https://github.com/Jerycodes/deepLearning-cfu-counting.git
cd deepLearning-cfu-counting
pip install -e ".[train,stats]"                            # in Colab: siehe docs/05_colab_workflow.md
cp configs/paths.example.yaml configs/paths.local.yaml     # eigene Pfade eintragen (nicht im Git)
pytest -q                                                  # Smoke-Tests mit synthetischem Mini-AGAR (CPU, ~1 min)
```

Das Notebook trainiert nichts neu und wertet das Testset nicht erneut aus – es lädt die gespeicherten Resultate aus `experiments/`.

<details>
<summary><b>Bilder vorbereiten</b> (aus der eigenen AGAR-Kopie, deterministisch)</summary>

Index und Splits liegen bereits im Repo (`data/index/`, `data/splits/`).

```bash
python scripts/check_raw_data.py                                    # ist die lokale AGAR-Kopie vollständig?
python scripts/prepare_images.py --subsets lowres --max-side 1024   # -> prepared_root/agar_lowres_1024 (+ .zip, 0.9 GB)
```

Ohne Rohdaten: fertiges ZIP `agar_lowres_1024.zip` per Link (siehe `docs/05_colab_workflow.md`).
</details>

<details>
<summary><b>Ein Experiment durchführen</b></summary>

```bash
python scripts/new_experiment.py --name E19_beispiel --base E00_baseline \
    --set data.augment_params.rotate_deg=180 --author <Name> \
    --why "Hypothese: warum sollte das etwas ändern?"
python -m cfu.train --config E19_beispiel     # schreibt Run-Ordner, results.csv und Journal-Eintrag
python scripts/results_table.py              # -> experiments/RESULTS.md
```

Training auf dem Cluster: `scripts/cscs/README.md`.
</details>

<details>
<summary><b>Datenpipeline</b> (einmalig mit Rohdaten – Ergebnis liegt im Repo)</summary>

```bash
python scripts/build_index.py        # Rohdaten -> data/index/agar_index.csv (+ Boxen)
python scripts/find_duplicates.py    # Mehrfach-Fotos derselben Schale -> dish_group
python scripts/make_splits.py        # official_v1 (wie im Paper) + grouped_v1 (Hauptprotokoll) + Reports
python scripts/check_split.py        # Split prüfen, auch ohne Rohdaten
```

Warum zwei Splits: [`docs/03_split_strategie.md`](docs/03_split_strategie.md) – kurz: die offiziellen Listen haben kein
Testset, und 9 % der Val-Bilder zeigen eine Schale, die auch im Training ist.
</details>

---

## 🏗️ Aufbau des Repos

```
configs/            base.yaml (Standardwerte) + experiments/E*.yaml (ein Experiment pro Datei, mit Hypothese)
src/cfu/            Python-Paket: Daten, Modelle, Training, Auswertung, Tracking, Fehleranalyse, Grad-CAM
scripts/            Datenpipeline (Index, Duplikate, Splits, Bilder), Experiment-Werkzeuge, CSCS-Skripte
data/index/         AGAR-Index (eine Zeile pro Bild, Metadaten, Schalen-Gruppen)
data/splits/        Split-Dateien + Reports mit Statistik – fix für alle Experimente
experiments/        JOURNAL.md, results.csv, RESULTS.md, runs/<NAME>/, final_test/
notebooks/          cfu_counting.ipynb – Abgabe-Notebook
docs/               Datensatz, Split-Strategie, Experiment-Protokoll, Colab/CSCS, Prinzipien
tests/              Smoke-Tests mit synthetischem Mini-AGAR
```

## 📏 Spielregeln

- Train = lernen, Val = entscheiden, **Test = einmal berichten** (`cfu.evaluate --split test --final`).
- Fotos derselben Schale nie über Splits verteilen; Split fixiert (CSV im Repo); Seeds gesetzt.
- Augmentation nur im Training und nur label-erhaltend (**keine Crops** – sie schneiden Kolonien ab).
- Normalisierung nur aus Trainingsdaten; bestes Checkpoint nach Val-Metrik; Early Stopping.
- Kein Lauf ohne Journal-Eintrag, kein Experiment ohne Hypothese, ein Faktor pro Experiment.
- Branches: `main` = Abgabe · `dev` = Integration · `exp/…` = Experimente · `feat/…` = Code ([`CONTRIBUTING.md`](CONTRIBUTING.md)).

---

## 👥 Team

<table>
<tr>
<td align="center" width="25%"><a href="https://github.com/Jerycodes"><img src="https://github.com/Jerycodes.png?size=100" width="80" alt=""><br><b>Jeremy Nathan</b></a><br><sub>@Jerycodes<br>Daten, Leakage-Fund und Split, Repo und Protokoll, Baseline, Laborpraxis, Makrai, Batchgrösse, Zählen nach Spezies, Zusammenführung</sub></td>
<td align="center" width="25%"><b>Katharina Hagen</b><br><sub>Colab-Vergleiche und erweiterte Erklärungen</sub></td>
<td align="center" width="25%"><a href="https://github.com/st1rl1ng"><img src="https://github.com/st1rl1ng.png?size=100" width="80" alt=""><br><b>Stirling Mulholland</b></a><br><sub>@st1rl1ng<br>Recherche aktueller Zählmethoden, Zusatzexperimente Detektion (YOLO) und Vision-LLM, Abgabeprüfung</sub></td>
<td align="center" width="25%"><a href="https://github.com/JJukic"><img src="https://github.com/JJukic.png?size=100" width="80" alt=""><br><b>Josip Jukic</b></a><br><sub>@JJukic<br>Experimente auf Clariden (E00–E16, Seeds), Dichtekarten-Modell, finaler Test, Cross-Domain, Notebook-Redaktion</sub></td>
</tr>
</table>

_Beiträge: Vorschlag aus dem Git-Verlauf (Stand 16.12.2026), von der Gruppe zu bestätigen._

---

## 📄 Daten und Lizenz

- **AGAR:** CC BY-NC 2.0 (NeuroSYS, https://agar.neurosys.com) – nicht kommerziell. Majchrowska et al., *AGAR: a microbial colony dataset for deep learning detection*, arXiv:2108.01234 (2021).
- **Makrai et al. 2023** (externer Test, nur Auswertung; Bilder nicht im Repo): *Annotated dataset for deep-learning-based bacterial colony detection*, Scientific Data 10, 497, https://doi.org/10.1038/s41597-023-02404-8; Daten: figshare 10.6084/m9.figshare.22022540.v3.
- **Code:** Lizenz noch festzulegen.
