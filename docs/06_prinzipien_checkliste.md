# Prinzipien aus den Modul-Folien – und wo sie im Code sitzen

| Prinzip (Folie) | Umsetzung |
|---|---|
| Train = lernen, Val = entscheiden, Test = einmal berichten (W3) | `cfu.train` sieht nur train/val; `cfu.evaluate --split test` verlangt `--final` und protokolliert in `experiments/final_test/` |
| Stratifizieren, Gruppen beachten, Duplikate, Split fixieren (W3) | `scripts/find_duplicates.py` (Schalen-Gruppen), `scripts/make_splits.py` (gruppiert + stratifiziert, CSV im Repo), `check_split.py` |
| Vorverarbeitung nur auf Train fitten (W3) | `data.normalize: train_stats` berechnet Mittel/Std nur aus Trainingsbildern (`compute_train_mean_std`) |
| Seeds setzen, Indizes speichern (W3/W4) | `cfu.utils.set_seed`, Split-CSV, Config-Snapshot pro Run |
| Loss passend zur Aufgabe (W3/W4): Regression → L1/MSE | `cfu.engine.build_loss`; E06/E07 vergleichen |
| Adam/AdamW als robuster Start, Scheduler (W3/W4) | `cfu.train.build_optimizer/build_scheduler` (AdamW + Cosine, Alternativen per Config) |
| Fünf Zeilen Trainingsschritt, `model.train()/eval()`, `no_grad` (W4) | `cfu.engine.train_one_epoch/predict` |
| Bestes Checkpoint, Early Stopping, Lernkurven (W4) | `select_metric`, `early_stopping_patience`, `plots/learning_curves.png` |
| Augmentation nur im Training, Label bleibt korrekt, Beispiele anschauen (W4) | `build_transforms(train=True)`; Flips/Drehungen/Farbjitter, keine Crops; Notebook Teil 5 zeigt Beispiele |
| Vortrainiertes Netz: Kopf vs. alles feintunen (W4) | `model.freeze_backbone` (E05 vs. E00) |
| Geräteunabhängiger Code, AMP (W4) | `cfu.utils.get_device` (`torch.accelerator`), `train.amp` |
| Typische Fehler (W4): eval vergessen, zero_grad, Augmentation auf Val, auf Test getuned | durch Engine/Loader-Design ausgeschlossen bzw. durch `--final`-Schranke erschwert |
| Statistik: Verteilungen, Vergleichbarkeit der Splits (Dozent) | `cfu.data.stats` (Chi², KS), Split-Reports, Notebook Teil 2/3 |
| Fehleranalyse: wo liegt das Netz daneben und warum (W2) | `val_predictions.csv`, `cfu.analysis` (Dichte, Spezies, Hintergrund, schlechteste Bilder), Grad-CAM |
