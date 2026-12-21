# Abgabe-Checkliste (Stand 16.12.2026, Abgabe 23.12.2026, 12:00 – vom Dozenten vom 18.12. verschoben)

Was bis zur Abgabe noch zu tun ist, wer es tun muss und in welcher Reihenfolge. Häkchen setzen, wenn erledigt.

## 1. Entwürfe prüfen (Gruppe – nur Menschen)

Die Vermerke «Entwurf Claude … zu prüfen» wurden am 21.12. entfernt. Die Texte (Blöcke unten) sind trotzdem noch zu lesen und bei Bedarf zu korrigieren.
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

- [x] **Makrai** (15.12.): externer Test mit der Baseline `E00_baseline` (Notebook Teil 12, Journal «Externer Test»). Mit dem finalen
      Modelltyp am 16.12. nachgeholt (siehe unten).
- [x] **Batchgrösse (E17_bs16, E17_bs64):** erledigt 16.12. (Notebook Teil 10, Journal «E17 Batchgrösse – Auswertung»). Gerechnet auf dem Mac Studio mit je drei
      Seeds und eigener Referenz auf demselben Gerät – drei Aufträge unter Actions > Mac Studio, Branch `abgabe/integration`:
      `bash scripts/mac/seeds.sh E00_baseline E00_baseline_studio`, `… E17_bs16 E17_bs16_studio`, `… E17_bs64 E17_bs64_studio`.
      Zusätzlich läuft auf Jeremys MacBook je ein Seed (`scripts/mac/run_batch_mps.sh`, Namen `*_mps`) – zweites Gerät als Wiederholung.
- [ ] **Optionale Nachläufe (Training, nur gemeinsam auf CSCS):**
      E11 mit 20 statt 15 Epochen (dann ändert E11 nur einen Faktor);
      E10 mit mehr Epochen (beste Epoche war 20/20). Beides ist für die Abgabe nicht zwingend – die Einschränkung
      steht bereits ehrlich im Journal.
- [ ] Rollen und GitHub-Namen in der Team-Tabelle (`README.md`).

- [x] **Makrai mit dem finalen Modelltyp** (16.12.): statt auf Clariden auf dem Mac Studio – E16 dort neu trainiert
      (`E16_density_r50_studio`) und mit den drei Studio-Baselines ausgewertet (`bash scripts/mac/makrai_studio.sh`; Notebook Teil 12,
      Nachtrag; Journal «Externer Test — Makrai mit E16 (Studio)»). E16 überträgt sich schlechter als die Baseline. E11 nicht ausgewertet
      (dark-Bilder fehlen auf dem Studio) – für die Abgabe nicht nötig.
- [ ] **README-Team:** Beiträge bestätigen, Stirlings Beitrag ergänzen, Hinweis «Vorschlag … zu bestätigen» entfernen.
- [ ] **KI-Nutzung:** Entscheid der Gruppe, ob sie in den Quellen (Notebook Teil 15) steht.

## 3. Zusammenführen (Reihenfolge)

**Stand 15.12.:** Alle Gruppen-Branches sind in `abgabe/integration` zusammengeführt (Journal «Integrationsnachtrag 15.12.»).
Statt der einzelnen PRs unten genügt: PR `abgabe/integration` → `dev`, prüfen, dann `dev` → `main`.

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
