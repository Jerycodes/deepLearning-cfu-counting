# Datensatz AGAR (Annotated Germs for Automated Recognition)

Majchrowska et al., *AGAR: a microbial colony dataset for deep learning detection*, arXiv:2108.01234 (2021),
NeuroSYS Research. Lizenz CC BY-NC 2.0, Zugang über Registrierung auf https://agar.neurosys.com.
Lokal: `AGAR_dataset/dataset/` (18'000 JPG + 18'000 JSON + `annotations.json`), `training_lists/` (6 Listen).

## Aufnahme (Paper)

| Subset | Kamera | Auflösung | Beleuchtung / Hintergrund | Bilder |
|---|---|---|---|---|
| bright | Nikon D3500, 24 Mpx | ~3600×4000 | geschlossene Box, weisser Ständer | 2'088 |
| dark | Nikon D3500 | ~3456×4000 | geschlossene Box, schwarzer Ständer | 9'649 |
| vague | Nikon D3500 | ~3200×4000 | Umgebungslicht, kontrastarm, schwer zu annotieren | 994 |
| lower-resolution (lowres) | IDS UI-5370CP, 4.2 Mpx monochrom, RGB aus 3 Filteraufnahmen | 2048×2048 | wechselnde Lichtquellen oben/unten | 5'269 |

Fünf Mikroorganismen (S. aureus, B. subtilis, P. aeruginosa, E. coli, C. albicans), als Rein- und **Mischkulturen**
(3'232 countable-Bilder mit zwei Spezies; vague-Subset > 80 % Mischkulturen, ohne B. subtilis/C. albicans).

## Annotation

- Pro Bild: `background`, `classes`, `colonies_number`, `labels` (Boxen x, y, width, height, class).
- Klassen über ID-Bereiche (`AGAR_id_list.md`): **countable** 12'273 (0–300 Kolonien, Boxen vorhanden),
  **empty** 1'216 (0 Kolonien), **uncountable** 4'511 (`colonies_number = -1`, keine Boxen → nicht für Regression).
- 337'497 Boxen, davon 336'442 Kolonien und 1'055 «Defect»/«Contamination» (505 Bilder) – zählen nicht als Kolonien.
- 438 Einzel-JSONs tragen eine falsche `sample_id` (±1); der Inhalt passt zum Dateinamen → **Dateiname ist massgebend**
  (geprüft: Boxen aus Einzel-JSON == Boxen aus `annotations.json` für die Dateinamen-ID).

## Verteilungen (Index `data/index/agar_index.csv`)

Koloniezahl countable, pro Subset:

| Subset | n | Mittel | Median | p95 | max |
|---|---|---|---|---|---|
| bright | 994 | 41.2 | 15 | 148 | 298 |
| dark | 5'998 | 31.6 | 16 | 118 | 300 |
| lowres | 4'424 | 19.5 | 13 | 55 | 225 |
| vague | 857 | 24.2 | 18 | 60 | 109 |

- Stark rechtsschief → Zielvariable `log1p(count)` (Experiment E07 prüft die Alternative), Dichteklassen
  0 / 1–10 / 11–50 / 51–100 / >100 für Stratifizierung und Fehleranalyse.
- Kolonie-Grösse (Median-Boxbreite relativ zur Bildbreite): bright 1.9 %, dark 3.1 %, lowres 4.3 %, vague 1.7 %.
  Bei 384 px Eingabe: lowres ≈ 16 px, dark ≈ 12 px, bright ≈ 7 px pro Kolonie → **Auflösung ist ein Kernfaktor** (E02).
- Spezies pro Subset und Split: siehe `data/splits/*_report.md`.

## Offizieller Split (`training_lists/`)

- Drei Gruppen: higher_resolution (bright + dark), lower_resolution, vague; je train/val ≈ 75/25, **zufällig**.
- Nur countable-Bilder (12'269 von 12'273; 4 dark-Bilder fehlen – es sind exakte Duplikate anderer Bilder).
- Kein Testset: im Paper diente Val zugleich als Test.
- Benchmarks (Detektion, Val): Faster R-CNN MAE 4.75 (higher-res) / 1.83 (lower-res); Cascade R-CNN 4.31 / 1.57;
  sMAPE 3.8–5.3 %. Unsere Regression ist ein anderer Ansatz (keine Lokalisierung) – Zahlen nur als Orientierung.

## Befund: Mehrfach-Fotos derselben Schale (Leakage)

Siehe `docs/03_split_strategie.md` und `data/index/agar_duplicate_pairs.csv`: 955 sichere Paare, 1'407 Bilder,
648 Schalen-Gruppen – vor allem dark ↔ lowres (dieselbe Schale mit beiden Kameras), dark ↔ dark und lowres ↔ lowres
(gedreht, andere Beleuchtung). 278 der 3'067 offiziellen Val-Bilder (9 %) haben ein Trainings-Foto derselben Schale.

## Was wir verwenden

- **Hauptdaten:** lowres countable + empty = 4'686 Bilder (grösste Kolonien, 2048² → 1024 px, 0.9 GB als ZIP).
- **Zweites Subset:** dark (6'621 Bilder) für Cross-Domain- und Kombinations-Experimente (E10, E11).
- **Nicht verwendet:** uncountable (keine Zahl), vorerst bright/vague (klein, kleinste Kolonien) – mögliche Erweiterung.
- **Externer Test:** Makrai et al. 2023 (369 Smartphone-Bilder, 24 Spezies, 2–747 Kolonien; vorbereitet in `makrai_prep/`).

## Stolperfallen

- `colonies_number` statt Boxenzahl verwenden (Defect-Boxen), uncountable ausschliessen (-1).
- Bilder sind nicht quadratisch (ausser lowres): Letterbox-Polsterung statt Crop, sonst gehen Kolonien verloren.
- Das Aufdruck-/Etikett auf der Schale ist in allen Bildern sichtbar – ein Netz könnte Text statt Kolonien lernen
  (Grad-CAM prüfen).
