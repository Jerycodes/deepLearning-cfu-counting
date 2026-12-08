# Experimente auf CSCS Clariden (GH200, SLURM, Account g234)

Clariden: 4 × GH200 pro Knoten (aarch64), Knoten werden **exklusiv** vergeben → ein Job nutzt alle 4 GPUs,
indem er 4 Läufe der Queue parallel abarbeitet. Software über die Container Engine (NGC-PyTorch-Image, `cfu.toml`),
darüber ein venv auf `$SCRATCH` mit unserem Paket. Daten und Checkpoints liegen auf `$SCRATCH/cfu/`
(Scratch wird nach 30 Tagen bereinigt – Checkpoints, die wir behalten wollen, rechtzeitig sichern).

## Einmalig

```bash
# 1) Auf dem Mac: Code + agar_lowres_1024 (≈0.9 GB) hochladen
bash scripts/cscs/sync_to_cscs.sh
# 2) Auf Clariden: venv anlegen, GPU prüfen, Smoke-Test (debug-Partition, ~5 min)
ssh -A clariden
cd ~/deepLearning-cfu-counting && bash scripts/cscs/setup.sh
```

Beim ersten `srun --environment=...` lädt die Container Engine das NGC-Image (~10 GB) – das dauert einige Minuten.

## Läufe starten und verfolgen

```bash
sbatch scripts/cscs/queue.sbatch configs/queues/wave1.txt
squeue -u $USER
tail -f logs/cfu-queue-<JOBID>.log
```

- Zeitlimit oder Abbruch: denselben Befehl nochmals einreichen – fertige Läufe (summary.json) werden übersprungen,
  angefangene neu gestartet.
- Nur prüfen, was laufen würde: `python3 scripts/run_queue.py configs/queues/wave1.txt --dry-run`.
- Neue Experimente: wie gewohnt mit `scripts/new_experiment.py` anlegen (Hypothese!), Zeile in eine Queue eintragen,
  `sync_to_cscs.sh --code-only`, einreichen.

## Resultate zurückholen (auf dem Mac)

```bash
bash scripts/cscs/sync_from_cscs.sh
```

Holt abgeschlossene Run-Ordner (ohne Checkpoints) und hängt neue Zeilen/Einträge an `experiments/results.csv`
und `experiments/JOURNAL.md` an – lokal Vorhandenes wird nie überschrieben. Danach Interpretation ergänzen und committen.

## Bilder nachprüfen (echte Kästchen · Modell-Zahl · Grad-CAM)

Grad-CAM braucht den Checkpoint, der auf `$SCRATCH` liegt – deshalb auf dem Cluster erzeugen (debug, ~2 min):

```bash
srun -A g234 -p debug -t 00:15:00 --environment=$PWD/scripts/cscs/cfu.toml bash -c \
  "source $SCRATCH/cfu/venv/bin/activate && export CFU_PREPARED_ROOT=$SCRATCH/cfu/prepared CFU_CHECKPOINT_ROOT=$SCRATCH/cfu/checkpoints && \
   python scripts/inspect_images.py --run E00_baseline_cscs"
```

Danach auf dem Mac `sync_from_cscs.sh` und `experiments/inspect/E00_baseline_cscs/index.html` öffnen.
Ohne Grad-CAM geht es auch lokal: `python scripts/inspect_images.py --run <RUN> --no-cam`.

## Abgabe-Notebook mit Outputs erzeugen

Das Notebook braucht Checkpoints und Bilder, die nur auf `$SCRATCH` liegen – deshalb auf Clariden ausführen (debug, ~5–10 min).
Es trainiert nichts und wertet das Testset nicht neu aus.

```bash
cd ~/deepLearning-cfu-counting && bash scripts/cscs/run_notebook.sh
```

Danach auf dem Mac abholen (überschreibt die lokale Notebook-Datei mit der ausgeführten Version):

```bash
cd ~/deepLearning-cfu-counting && rsync -av clariden:deepLearning-cfu-counting/notebooks/cfu_counting.ipynb notebooks/cfu_counting.ipynb
```

## Regeln (wie in CLAUDE.md)

- Testset nicht anfassen; Modellwahl nur auf Val.
- `train.num_workers=16` setzt die Queue für alle Läufe – technische Einstellung, kein Experiment-Faktor.
- Vergleiche nur zwischen Läufen auf derselben Hardware (deshalb `E00_baseline_cscs` als GH200-Referenz).
