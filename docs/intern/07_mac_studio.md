# Mac Studio: Läufe auf Jeremys Mac (Anleitung für die DL-Gruppe)

> **Nicht mehr in Betrieb (22.12.2026):** Vor der Veröffentlichung des Repos wurden der Workflow `.github/workflows/macstudio.yml` und die selbst gehosteten Runner entfernt. GitHub rät von selbst gehosteten Runnern in öffentlichen Repos ab, weil fremder Code über Pull Requests auf dem Rechner laufen könnte. Die Anleitung bleibt als Dokumentation, wie die Läufe `*_studio` entstanden sind (Skripte in `scripts/mac/`).

Stand 9.12.2026. Freiwillig: Colab läuft weiter wie bisher. Ihr könnt auf dem Mac Studio rechnen, Colab benutzen oder beides.

## Was es ist

- Ein Startknopf auf GitHub: Ihr wählt einen Branch und schreibt einen Befehl. Der Mac Studio holt den Branch, führt den Befehl aus und schreibt die Ergebnisse auf denselben Branch zurück.
- Es gibt keine Vorlage. Jeder Befehl, der sich im Terminal ausführen lässt, geht: ein Skript, eine Config, ein Notebook, `pytest`.
- Gerechnet wird auf der Grafikeinheit des Mac (PyTorch `mps`, fp32). Bis zu vier Läufe laufen gleichzeitig. Ein fünfter wartet, bis einer frei ist.
- Euer Code und eure Notebooks bleiben bei euch und auf GitHub. Auf dem Mac gibt es kein Konto für euch.

## Einmal vorher

- Der Startknopf ist die Datei `.github/workflows/macstudio.yml` auf `dev`.
- Der Branch, den ihr startet, braucht die Datei auch. Ältere Branches bringt ihr einmal nach: `git merge dev`.
- Getestet am 9.12.2026 mit `python -m cfu.train --config E00_baseline --smoke`: rechnet auf `mps`, Ergebnisse kommen als Commit zurück.

## Starten

Auf GitHub:

1. Repo > **Actions** > links **Mac Studio** > rechts **Run workflow**.
2. Den Branch wählen, zum Beispiel `exp/E03_no_augment`.
3. Den Befehl eintragen und **Run workflow** drücken.

Im Terminal, mit der GitHub CLI:

```bash
gh workflow run macstudio.yml --ref exp/E03_no_augment -f befehl="python -m cfu.train --config E03_no_augment"
gh run watch        # zuschauen
```

Die Felder:

| Feld | Bedeutung |
|---|---|
| `befehl` | Was im Repo ausgeführt wird, im Hauptordner des Repos |
| `zurueckschreiben` | An (Vorgabe): Neue und geänderte Dateien kommen als Commit auf denselben Branch |
| `zusatzpakete` | Optional, nur für diesen Lauf, zum Beispiel `nbconvert ipykernel` |
| `finaler_test` | Nur ankreuzen, wenn der Befehl absichtlich den finalen Test (`--final`) ausführt. Ohne Haken bricht ein Befehl mit `--final` ab, bevor er etwas tut. |

## Beispiele

Nur Beispiele, keine Vorgabe:

```bash
python -m cfu.train --config E00_baseline --smoke                      # Pipeline prüfen, meldet "auf mps"
python -m cfu.train --config E03_no_augment --set train.num_workers=6  # ein Training
python -m cfu.evaluate --run E03_no_augment --external makrai          # eine Auswertung
pytest -q                                                              # die Tests
jupyter nbconvert --to notebook --execute --inplace notebooks/cfu_counting.ipynb   # ein Notebook (zusatzpakete: nbconvert ipykernel)
```

## Was auf dem Mac gilt

- **Daten:** `agar_lowres_1024` und `makrai_prep` liegen auf dem Mac. Die Pfade sind schon gesetzt (`CFU_PREPARED_ROOT`, `CFU_MAKRAI_ROOT`, `CFU_CHECKPOINT_ROOT`), `paths.local.yaml` braucht ihr nicht. Die Rohdaten (AGAR_dataset) liegen bewusst nicht dort. `python -m cfu.paths` zeigt den Stand. Die dark-Ordner kommen später dazu.
- **Checkpoints:** `best.pt` landet zusätzlich in einem gemeinsamen `checkpoint_root` auf dem Mac. So kann jede und jeder die Läufe der anderen auswerten. Checkpoints kommen nie ins Git.
- **Python:** Der Mac baut die Umgebung aus `pyproject.toml` des Branches, mit allen Extras, sonst aus `requirements*.txt`. Die Fassung kommt aus `.python-version`, sonst gilt 3.12. Gleiche Abhängigkeiten heisst gleiche Umgebung, sie wird wiederverwendet. Beim Bau nimmt er nur Paketfassungen, die mindestens 7 Tage alt sind (Schutz vor manipulierten Paketen). Ein neues Paket tragt ihr in `pyproject.toml` ein oder gebt es als `zusatzpakete` mit.
- **`src/`** ist im Suchpfad, wie nach `pip install -e .`. `python -m cfu...` und `python scripts/...` gehen ohne Installation.
- **Grafikeinheit:** `PYTORCH_ENABLE_MPS_FALLBACK=1` ist gesetzt. Fehlt einer Operation die mps-Umsetzung, rechnet sie auf dem Prozessor, statt abzubrechen. T4 (fp16) und mps (fp32) liefern leicht andere Zahlen. Vergleicht Faktor-Experimente nur mit einer Baseline vom selben Gerät, zum Beispiel einem E00 auf dem Mac.
- **Speicher:** Ein Lauf darf auf der Grafikeinheit höchstens 24 GiB belegen. So haben vier Läufe und Jeremys Sprachmodell nebeneinander Platz. Ein Training von ResNet18 braucht weit weniger. Wird es zu knapp, meldet PyTorch «MPS backend out of memory». Dann kleinere Batches nehmen oder Jeremy fragen. Der Wert ist vorläufig, bis er gemessen ist.
- **Datenlader:** Der Mac hat 30 Kerne. Vorläufig empfohlen: `--set train.num_workers=6`. Nach der Messung kommt hier ein fester Wert.
- **Dauer:** Ein Lauf darf höchstens 24 Stunden dauern. **Cancel run** auf GitHub bricht ihn ab.
- **Ausgabe:** Alles, was der Befehl ausgibt, steht im Logbuch des Laufs auf GitHub. Oben auf der Seite des Laufs steht eine Zusammenfassung: Dauer, Python, Gerät und der höchste Speicherbedarf.

## Zurückschreiben

- Nur auf den Branch, auf dem ihr gestartet habt, und nur wenn der Befehl ohne Fehler endet. Nie auf `main` oder `dev`.
- Es gilt `.gitignore`. Zusätzlich kommen nie ins Git: Gewichte und Checkpoints (`*.pt` und ähnliche), Archive, Fotos (`*.jpg`), Dateien über 20 MB, Workflow-Dateien und Zwischendateien von Python (`__pycache__`). Die Zusammenfassung nennt, was ausgelassen wurde.
- Hat jemand den Branch inzwischen verändert, setzt der Mac die Ergebnisse obendrauf. Geht das nicht ohne Konflikt, landen sie auf einem eigenen Branch `macstudio/<branch>/lauf-<nummer>`.
- Der Commit trägt euren Namen als Autor.
- Vor einem eigenen `git push` also zuerst `git pull`.

## Grenzen

- Internet gibt es nur verschlüsselt (https) zu öffentlichen Adressen: Pakete, GitHub, vortrainierte Gewichte. Mehr braucht ein Lauf nicht.
- Programme, die einen eigenen Server auf `localhost` öffnen und sich dann selbst ansprechen, gehen nicht. Notebooks gehen mit `jupyter nbconvert --execute` oder `jupyter execute`. papermill geht nicht.
- Ein Lauf sieht nur das Repo, die Daten und die Checkpoints, sonst nichts vom Mac.
- Programme mit Sonderrechten von macOS (zum Beispiel `ps`, `top`, `sudo`) starten in einem Lauf nicht. Python-Pakete wie `psutil` gehen.
- Rechnen mehrere Läufe gleichzeitig, wird jeder etwas langsamer.

Fragen und Probleme: an Jeremy.
