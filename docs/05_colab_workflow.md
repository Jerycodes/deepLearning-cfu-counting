# Colab-Workflow (GPU)

## Daten für Colab: ein ZIP pro Subset

Für alle Experimente reicht `agar_lowres_1024.zip` (0.9 GB, 4'686 Bilder auf 1024 px), für E10/E11 zusätzlich
`agar_dark_1024.zip`, für den externen Test `makrai_prep.zip` (73 MB). Wer die AGAR-Rohdaten lokal hat, erzeugt das ZIP
selbst (`python scripts/check_raw_data.py`, dann `python scripts/prepare_images.py --subsets lowres --max-side 1024`) –
das Ergebnis ist bei allen identisch. In die Setup-Zelle des Notebooks (`DATA_SOURCES`) kommt dann entweder ein Link
oder nichts (Variante C). Drei Möglichkeiten:

| Variante | Vorgehen | Im Notebook |
|---|---|---|
| **A · Google-Drive-Datei (empfohlen)** | ZIP in das eigene Google Drive hochladen → Rechtsklick → Freigeben → «Jeder mit dem Link» → Link kopieren | Link eintragen; das Notebook lädt per `gdown` direkt nach `/content` (ca. 1 Minute), kein Drive-Mount nötig |
| **B · GitHub-Release** | Im Repo «Releases → Draft a new release», ZIP als Asset anhängen (max. 2 GB pro Datei) | Asset-URL eintragen; bei privatem Repo wird das Colab-Secret `GH_TOKEN` mitgeschickt |
| **C · eigener Drive-Ordner** | ZIP nach `MyDrive/dl_projekt/data/` legen (jede/r in sein eigenes Drive) | Link leer lassen; das Notebook bindet Drive ein und entpackt von dort |

Checkpoints (`best.pt`, 45 MB pro Lauf) werden nach `MyDrive/dl_projekt/checkpoints/<RUN>/` gesichert, damit ein
Laufzeit-Abbruch nichts kostet (`USE_DRIVE_FOR_CHECKPOINTS = True`, bindet Drive ein).

## Pro Sitzung (Notebook `notebooks/cfu_counting.ipynb`, Teil 0 macht das automatisch)

1. Laufzeit → Laufzeittyp ändern → **T4 GPU**.
2. Teil 0 ausführen: Repo klonen, `pip install -e .`, ZIP laden und entpacken, Pfade setzen.
3. Experimente in Teil 8 starten (`RUN = [...]`) oder direkt in einer Zelle:
   `!python -m cfu.train --config E00_baseline`
4. Nach dem Lauf: Interpretation ins Journal, dann committen und pushen (unten) – oder den Ordner `experiments/`
   herunterladen und lokal committen.

## Privates Repo aus Colab klonen und pushen

- GitHub → Settings → Developer settings → Personal access tokens (fine-grained) → nur dieses Repo, Contents: Read and write.
  Token als Colab-Secret `GH_TOKEN` speichern (Schlüssel-Symbol links) und im Notebook holen:
  `from google.colab import userdata; os.environ["GH_TOKEN"] = userdata.get("GH_TOKEN")`.
- Klonen: `REPO_URL = f"https://{os.environ['GH_TOKEN']}@github.com/Jerycodes/deepLearning-cfu-counting.git"`.
- Pushen: `!git config user.name "<Name>" && git config user.email "<mail>"`, dann
  `!git add configs experiments && git commit -m "E03: ..." && git push`.

## Rechenzeit (T4, Richtwerte)

| Setup | pro Epoche | 20 Epochen |
|---|---|---|
| ResNet18, 384 px, 3'000 Trainingsbilder (lowres), Batch 32, AMP | ~45–70 s | ~20 min |
| ResNet18, 224 px | ~25 s | ~8 min |
| ResNet18, 512 px, Batch 16 | ~2 min | ~40 min |
| SmallCNN, 384 px | ~35 s | ~12 min |

Tipps: `--set train.epochs=3` zum Ausprobieren; `data.max_train_images: 1000` für schnelle Vorab-Tests;
bei «CUDA out of memory» Batch halbieren; Colab trennt nach ~90 min Inaktivität – Checkpoints liegen auf Drive.
Budget: pro Mitglied und Tag reichen die freien GPU-Stunden für 3–5 Experimente.
