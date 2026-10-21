# data/

| Ordner | Inhalt | Im Git? |
|---|---|---|
| `index/agar_index.csv` | eine Zeile pro AGAR-Bild: Subset, Klasse, Koloniezahl, Spezies, Grösse, offizieller Split, `dish_group` | ja |
| `index/agar_boxes.csv.gz` | alle 337'497 Boxen (für Kolonie-Grösse, Duplikat-Erkennung, Visualisierung) | ja |
| `index/agar_duplicate_pairs.csv` | sichere Paare «dieselbe Schale» mit Distanzmass und offiziellem Split | ja |
| `index/duplicate_null_check.csv` | Falsch-positiv-Rate der Duplikat-Schwellen | ja |
| `splits/official_v1.csv` | 1:1 Paper-Protokoll (nur countable, train/val) | ja |
| `splits/grouped_v1.csv` | Hauptprotokoll train/val/test, gruppiert + stratifiziert | ja |
| `splits/*_report.md`, `figures/` | Statistik und Tests zu jedem Split | ja |
| `raw/` | Rohdaten (AGAR 31 GB, Makrai) – oder Pfad in `configs/paths.local.yaml` | nein |
| `prepared/` | verkleinerte Bilder (`agar_lowres_1024/images/*.jpg` + `labels.csv`) | nein |

Split-Spalten: `image_id, split, subset, count_class, n_colonies, species, density_bin, dish_group, official_split`.
Prüfen: `python scripts/check_split.py` oder `--image <id>` für ein einzelnes Bild und seine Schalen-Gruppe.
