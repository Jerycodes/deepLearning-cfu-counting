"""PyTorch-Dataset, Augmentation und DataLoader für die Koloniezählung.

Prinzipien (Folien Woche 3/4), die hier fest eingebaut sind:
    - Augmentation nur im Training; Val/Test werden nur skaliert und normalisiert.
    - Nur label-erhaltende Augmentation: Flips und Drehungen (die Platte ist rund, die Zahl bleibt gleich),
      leichte Farb-/Helligkeitsänderung (andere Beleuchtung). KEINE Zufalls-Crops – die würden Kolonien
      abschneiden und das Label (die Zahl) falsch machen.
    - Bilder werden auf ein Quadrat gepolstert (Letterbox) statt beschnitten -> keine Kolonie geht verloren.
    - Normalisierung: ImageNet-Werte (vortrainierte Netze) oder Mittelwert/Std NUR aus den Trainingsdaten.
    - Der Split kommt immer aus data/splits/<name>.csv im Repo, nie aus dem Datenordner.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from cfu import repo_root
from cfu.data.schema import density_bin
from cfu.data.splits import load_split
from cfu.paths import get_path

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------------------------
# Tabellen: welche Bilder gehören zu welchem Split
# ----------------------------------------------------------------------------------------------

def load_tables(cfg: dict) -> tuple[pd.DataFrame, Path]:
    """Gibt (Tabelle aller nutzbaren Bilder mit Spalte split, Bildordner) zurück."""
    data = cfg["data"]
    prepared = get_path("prepared_root") / data["prepared"]
    labels = pd.read_csv(prepared / "labels.csv", dtype={"image_id": str})
    split_path = Path(data["split_file"])
    if not split_path.is_absolute():
        split_path = repo_root() / split_path
    split = load_split(split_path)[["image_id", "split", "dish_group"]]
    df = labels.merge(split, on="image_id", how="inner", suffixes=("", "_split"))
    if "dish_group_split" in df.columns:
        df["dish_group"] = df["dish_group_split"]
        df = df.drop(columns=["dish_group_split"])
    if data.get("subsets"):
        df = df[df["subset"].isin(data["subsets"])]
    if not data.get("include_empty", True):
        df = df[df["count_class"] != "empty"]
    df = df[df["n_colonies"] >= 0]
    df = apply_species_options(df, data)
    df["density_bin"] = df["n_colonies"].apply(density_bin)
    df["path"] = [str(prepared / "images" / f"{i}.jpg") for i in df["image_id"]]
    return df.reset_index(drop=True), prepared


def species_counts(label: str, boxes_file: str | Path | None = None) -> pd.Series:
    """Anzahl Kolonien einer Spezies pro Bild (image_id -> Zahl), aus den AGAR-Boxen; Defekte zählen nicht."""
    path = Path(boxes_file) if boxes_file else repo_root() / "data" / "index" / "agar_boxes.csv.gz"
    b = pd.read_csv(path, dtype={"image_id": str})
    b = b[b["is_colony"].astype(bool) & (b["label"] == label)]
    return b.groupby("image_id").size()


def apply_species_options(df: pd.DataFrame, data: dict) -> pd.DataFrame:
    """Optionen für die Frage «Zählt das Modell nur die gewünschte Spezies?» (E18, Idee aus der Laborpraxis).

    data.species_filter: Liste von Spezies-Kombinationen (Spalte species_set, z.B. ["E.coli"] = nur Reinkulturen
        von E. coli). Leere Platten bleiben dabei, wenn include_empty gilt. Gilt für Train und Val.
    data.count_species: Ziel ist die Zahl der Kolonien DIESER Spezies (Spalte n_target, 0 ohne diese Spezies)
        statt aller Kolonien – ein Etikett pro Spezies statt einer Zahl pro Platte.
    """
    sp_filter = data.get("species_filter")
    if sp_filter:
        if "species_set" not in df.columns:  # ältere labels.csv: Spezies aus dem Index im Repo holen
            idx = pd.read_csv(repo_root() / "data" / "index" / "agar_index.csv", dtype={"image_id": str},
                              usecols=["image_id", "species_set"])
            df = df.merge(idx, on="image_id", how="left")
        keep = df["species_set"].isin(list(sp_filter))
        if data.get("include_empty", True):
            keep |= df["count_class"] == "empty"
        df = df[keep]
    if data.get("count_species"):
        counts = species_counts(data["count_species"], data.get("boxes_file"))
        df = df.assign(n_target=df["image_id"].map(counts).fillna(0).astype(int).to_numpy())
    return df


def external_table(name: str) -> pd.DataFrame:
    """Externer Testdatensatz (z.B. Makrai) als Tabelle mit Spalte path."""
    if name == "makrai":
        from cfu.data.makrai import makrai_index

        root = get_path("makrai_root")
        df = makrai_index(root)
        df["path"] = [str(root / f) for f in df["file"]]
        return df
    raise ValueError(f"Unbekannter externer Datensatz: {name}")


# ----------------------------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------------------------

class PadToSquare:
    """Letterbox: Bild auf Quadrat polstern (Füllfarbe = Bildrand-Mittel), nichts abschneiden."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        s = max(w, h)
        arr = np.asarray(img)
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
        fill = tuple(int(v) for v in border.reshape(-1, arr.shape[-1]).mean(0))
        canvas = Image.new("RGB", (s, s), fill)
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        return canvas


class RandomRot90:
    def __call__(self, img):
        k = int(torch.randint(0, 4, (1,)))
        return torch.rot90(img, k, dims=(-2, -1)) if k else img


def build_transforms(cfg: dict, train: bool, mean=None, std=None):
    data = cfg["data"]
    size = int(data["input_size"])
    mean = mean or (IMAGENET_MEAN if data.get("normalize", "imagenet") == "imagenet" else [0.5, 0.5, 0.5])
    std = std or (IMAGENET_STD if data.get("normalize", "imagenet") == "imagenet" else [0.5, 0.5, 0.5])
    steps = [PadToSquare(), v2.Resize((size, size), antialias=True), v2.ToImage()]
    aug = data.get("augment_params", {}) or {}
    if train and data.get("augment", True):
        if aug.get("hflip", True):
            steps.append(v2.RandomHorizontalFlip())
        if aug.get("vflip", True):
            steps.append(v2.RandomVerticalFlip())
        if aug.get("rot90", True):
            steps.append(RandomRot90())
        if aug.get("rotate_deg", 0):
            steps.append(v2.RandomRotation(aug["rotate_deg"]))
        cj = aug.get("color_jitter", 0.0)
        if cj:
            steps.append(v2.ColorJitter(brightness=cj, contrast=cj, saturation=cj / 2))
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=mean, std=std)]
    return v2.Compose(steps)


# ----------------------------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------------------------

class CFUDataset(Dataset):
    """Ein Element: (Bild-Tensor [3,S,S], Ziel (float, ggf. log1p), Zeilenindex)."""

    def __init__(self, table: pd.DataFrame, transform, target: str = "log1p"):
        self.table = table.reset_index(drop=True)
        self.transform = transform
        self.target = target
        # n_target: Zahl der Kolonien einer bestimmten Spezies (data.count_species), sonst alle Kolonien
        col = "n_target" if "n_target" in self.table.columns else "n_colonies"
        counts = self.table[col].to_numpy(dtype=np.float32)
        self.y = np.log1p(counts) if target == "log1p" else counts

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        img = Image.open(self.table.at[i, "path"]).convert("RGB")
        x = self.transform(img)
        return x, torch.tensor(self.y[i], dtype=torch.float32), i


def to_counts(pred: np.ndarray, target: str) -> np.ndarray:
    """Modell-Output zurück in den Zähl-Raum (für Metriken immer in Kolonien, nie in log)."""
    if target == "density":  # Dichtekarten [N,1,h,w] -> Summe = Zahl
        from cfu.data.density import density_to_counts
        return np.clip(density_to_counts(pred), 0, None)
    out = np.expm1(pred) if target == "log1p" else pred
    return np.clip(out, 0, None)


def compute_train_mean_std(table: pd.DataFrame, size: int = 128, max_images: int = 300, seed: int = 0) -> tuple[list, list]:
    """Mittelwert/Std der Trainingsbilder (Stichprobe) – Prinzip «Vorverarbeitung nur auf Train fitten»."""
    rng = np.random.default_rng(seed)
    paths = table["path"].to_numpy()
    if len(paths) > max_images:
        paths = rng.choice(paths, max_images, replace=False)
    acc = np.zeros(3)
    acc2 = np.zeros(3)
    n = 0
    for p in paths:
        a = np.asarray(Image.open(p).convert("RGB").resize((size, size)), dtype=np.float64) / 255
        acc += a.reshape(-1, 3).sum(0)
        acc2 += (a.reshape(-1, 3) ** 2).sum(0)
        n += size * size
    mean = acc / n
    std = np.sqrt(acc2 / n - mean ** 2)
    return mean.round(4).tolist(), std.round(4).tolist()


def build_loaders(cfg: dict, verbose: bool = True) -> dict:
    """train/val-DataLoader (und die Tabellen) gemäss Config. Test wird hier bewusst NICHT geladen."""
    df, prepared = load_tables(cfg)
    data, tr = cfg["data"], cfg["train"]
    train_tab = df[df["split"] == "train"]
    val_tab = df[df["split"] == "val"]
    if data.get("max_train_images"):
        train_tab = train_tab.sample(min(len(train_tab), int(data["max_train_images"])), random_state=tr.get("seed", 42))
    if data.get("max_val_images"):
        val_tab = val_tab.sample(min(len(val_tab), int(data["max_val_images"])), random_state=tr.get("seed", 42))
    mean = std = None
    if data.get("normalize") == "train_stats":
        mean, std = compute_train_mean_std(train_tab)
        cfg["data"]["normalize_values"] = {"mean": mean, "std": std}
    if data.get("target") == "density":
        from cfu.data.density import DensityDataset, load_colony_points
        pts = load_colony_points(data.get("boxes_file"))
        train_ds = DensityDataset(train_tab, cfg, True, mean, std, pts)
        val_ds = DensityDataset(val_tab, cfg, False, mean, std, pts)
    else:
        train_ds = CFUDataset(train_tab, build_transforms(cfg, True, mean, std), data.get("target", "log1p"))
        val_ds = CFUDataset(val_tab, build_transforms(cfg, False, mean, std), data.get("target", "log1p"))
    nw = int(tr.get("num_workers", 2))
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=int(tr["batch_size"]), shuffle=True, num_workers=nw,
                              pin_memory=pin, drop_last=False, persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=int(tr.get("eval_batch_size", tr["batch_size"] * 2)), shuffle=False,
                            num_workers=nw, pin_memory=pin, persistent_workers=nw > 0)
    if verbose:
        print(f"Daten: {prepared.name} | Split {Path(data['split_file']).name} | Subsets {data.get('subsets')} | "
              f"train {len(train_ds)} / val {len(val_ds)} Bilder | Eingabe {data['input_size']} px | Ziel {data.get('target')}")
    return {"train": train_loader, "val": val_loader, "train_table": train_tab, "val_table": val_tab,
            "mean": mean, "std": std}


def build_eval_loader(cfg: dict, table: pd.DataFrame, batch_size: int | None = None) -> DataLoader:
    """Loader ohne Augmentation für Val/Test/extern (gleiche Normalisierung wie im Training)."""
    nv = cfg["data"].get("normalize_values") or {}
    if cfg["data"].get("target") == "density":
        from cfu.data.density import DensityDataset
        ds = DensityDataset(table, cfg, False, nv.get("mean"), nv.get("std"))
    else:
        ds = CFUDataset(table, build_transforms(cfg, False, nv.get("mean"), nv.get("std")), cfg["data"].get("target", "log1p"))
    bs = batch_size or int(cfg["train"].get("eval_batch_size", cfg["train"]["batch_size"] * 2))
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=int(cfg["train"].get("num_workers", 2)))
