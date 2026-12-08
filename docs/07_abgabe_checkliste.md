# Abgabe-Checkliste (Stand 09.12.2026, Abgabe 18.12.2026, 12:00)

Was bis zur Abgabe noch zu tun ist, wer es tun muss und in welcher Reihenfolge. Häkchen setzen, wenn erledigt.

## 1. Entwürfe prüfen (Gruppe – nur Menschen)

Alle mit _«Entwurf Claude … zu prüfen»_ markierten Stellen lesen, korrigieren und die Markierung entfernen.
Ein automatischer Abgleich der Zahlen gegen `results.csv` fand keine Abweichung, deckt aber nur wenige Stellen ab –
inhaltliches Lesen ist nötig. Vorschlag: nach Blöcken aufteilen.

| Block | Stellen | Wer |
|---|---|---|
| A – Welle 1 (Baseline, Seeds, Faktoren) | Journal: E00_baseline_s7/_s123/_cscs, E03, E02_res224_cscs, E06, E08, E09_lr_1e-3, E02_res512, E07, E05, E04, E09_lr_1e-4 | |
| B – Paper-Split und Welle 2 | Journal: E01_paper_split, E02_res512_s7/_s123, E06_loss_mse_s7/_s123, E12, E13_resnet34, E15 | |
| C – Dichtekarte und ResNet50 | Journal: E14_density (+ s7, s123), E13_resnet50 (+ s7, s123), E16_density_r50 (+ s7, s123) | |
| D – Generalisierung und Schluss | Journal: E10, E11, Cross-Domain, Nachträge vom 09.12.; Notebook Teil 15 (Fazit) | |

Die beiden Smoke-Einträge (`baseline_smoke_smoke`, `E00_baseline_smoke`) brauchen keine Interpretation (Nachtrag vom 09.12.).

## 2. Entscheide der Gruppe

- [ ] **Makrai:** im Notebook als «nicht durchgeführt» begründet (Teil 0, 12, 15). Wenn doch gewünscht: nur Auswertung,
      kein Training – `python -m cfu.evaluate --run E16_density_r50 --external makrai` (und `E11_lowres_dark`) auf CSCS,
      weil dort die Checkpoints liegen; vorher Makrai-Daten bereitstellen. Danach Teil 12/15 und Journal ergänzen.
- [ ] **Optionale Nachläufe (Training, nur gemeinsam auf CSCS):**
      E11 mit 20 statt 15 Epochen (dann ändert E11 nur einen Faktor);
      E10 mit mehr Epochen (beste Epoche war 20/20). Beides ist für die Abgabe nicht zwingend – die Einschränkung
      steht bereits ehrlich im Journal.
- [ ] Rollen und GitHub-Namen in der Team-Tabelle (`README.md`).

## 3. Zusammenführen (Reihenfolge)

1. [ ] PR #1 `JJ/exp-E00-baseline` → `dev` (Läufe, Journal, Notebook)
2. [ ] PR #2 `feat/docs-cleanup` → `dev` (Doku, `RESULTS.md`)
3. [ ] PR `feat/abgabe-fazit` → `dev` (Bugfix `git_commit`, Test-Absicherung, Nachträge, Notebook) – baut auf PR #1 auf
4. [ ] Nach den Merges auf `dev`: `python scripts/results_table.py` und `pytest -q`
5. [ ] `dev` → `main`

## 4. Abgabe (nur Menschen)

- [ ] Abgabe-Notebook auf Stand `main` ausführen (CSCS: `scripts/cscs/run_notebook.sh`), Outputs stehen lassen,
      jeden Teil 0–15 kurz durchsehen; committen.
- [ ] Repo **öffentlich** stellen (GitHub → Settings → Danger Zone; nur der Besitzer, Jeremy).
- [ ] Prüfen, dass das Notebook auf GitHub mit Outputs angezeigt wird (bei >25 MB evtl. nicht – dann zusätzlich als HTML/PDF).
- [ ] Moodle: Notebook + GitHub-Link hochladen (ein Mitglied genügt). Empfehlung: 2–3 Tage Puffer.
