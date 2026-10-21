# Colab-Workflow (GPU)

## Einmalig: Daten auf Google Drive

1. Jeremy legt `agar_lowres_1024.zip` (~1.1 GB) und `agar_dark_1024.zip` (~1.7 GB) in einen **geteilten Drive-Ordner**
   `dl_projekt/data/` (Freigabe an die Gruppe: «Betrachter» reicht). Optional `makrai_prep.zip` (73 MB).
2. Jedes Mitglied fügt den geteilten Ordner seinem Drive hinzu («Verknüpfung zu Drive hinzufügen»), damit er unter
   `MyDrive/dl_projekt/` erscheint.
3. Checkpoints landen in `MyDrive/dl_projekt/checkpoints/<RUN>/best.pt` (nicht im Git).

## Pro Sitzung (Notebook `notebooks/cfu_counting.ipynb`, Teil 0 macht das automatisch)

```python
# Laufzeit -> Laufzeittyp ändern -> T4 GPU
!git clone https://github.com/<org>/deepLearning-cfu-counting.git   # privat: Token nötig, siehe unten
%cd deepLearning-cfu-counting
!pip install -q -e .

from google.colab import drive; drive.mount("/content/drive")
!mkdir -p /content/data && unzip -q -n /content/drive/MyDrive/dl_projekt/data/agar_lowres_1024.zip -d /content/data

import os
os.environ["CFU_PREPARED_ROOT"] = "/content/data"
os.environ["CFU_CHECKPOINT_ROOT"] = "/content/drive/MyDrive/dl_projekt/checkpoints"
os.environ["CFU_MAKRAI_ROOT"] = "/content/data/makrai_prep"     # nur für den externen Test

!python -m cfu.train --config E00_baseline
```

Nach dem Lauf: Run-Ordner, `results.csv` und Journal sind im geklonten Repo unter `/content/deepLearning-cfu-counting`
geändert → committen und pushen (siehe unten) oder den Ordner `experiments/` herunterladen und lokal committen.

## Privates Repo aus Colab klonen und pushen

- GitHub → Settings → Developer settings → Personal access tokens (fine-grained) → Zugriff nur auf dieses Repo,
  Contents: Read and write. Token als Colab-Secret `GH_TOKEN` speichern (Schlüssel-Symbol links).
- Klonen: `!git clone https://$GH_TOKEN@github.com/<org>/deepLearning-cfu-counting.git`
  (im Notebook: `from google.colab import userdata; token = userdata.get("GH_TOKEN")`).
- Pushen: `!git config user.name "<Name>" && git config user.email "<mail>"`, dann
  `!git add configs experiments && git commit -m "E03: ..." && git push`.

## Rechenzeit (T4, Richtwerte)

| Setup | pro Epoche | 20 Epochen |
|---|---|---|
| ResNet18, 384 px, 4'000 Trainingsbilder (lowres), Batch 32, AMP | ~60–90 s | ~25 min |
| ResNet18, 224 px | ~30 s | ~10 min |
| ResNet18, 512 px, Batch 16 | ~2–3 min | ~50 min |
| SmallCNN, 384 px | ~40 s | ~15 min |

Tipps: `--set train.epochs=3` zum Ausprobieren; `data.max_train_images: 1000` für schnelle Vorab-Tests;
bei «CUDA out of memory» Batch halbieren; Colab trennt nach ~90 min Inaktivität – Checkpoints liegen auf Drive.
Budget: pro Mitglied und Tag reichen die freien GPU-Stunden für 3–5 Experimente.
