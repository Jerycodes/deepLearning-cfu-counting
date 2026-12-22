"""Zusatzexperiment: Vision-LLM zählt Kolonien (allgemeine KI gegen spezialisiertes CNN).

Ablauf (alle Schritte idempotent, Antworten werden roh gecacht):
    sample   50 Val-Bilder aus lower-res ziehen (Seed 42, je Schalen-Gruppe höchstens ein Bild,
             geschichtet nach Dichteklasse). Testset wird nie gelesen: Filter split == "val".
    count    Jedes Bild an die Vision-LLMs schicken (LiteLLM-Proxy, OpenAI-kompatibel).
             Rohantwort pro Modell und Bild in raw/<modell>/<image_id>.json; vorhandene Dateien
             werden nicht neu angefragt (ein Abbruch kostet nichts doppelt).
    analyze  Mit den vorhandenen Val-Vorhersagen von E00_baseline_cscs und E16_density_r50
             vergleichen: Metriken wie cfu.metrics, Plots, predictions.csv, metrics.json.

Aufruf (aus dem Repo-Root, Pakete über uv):
    set -a; . ~/.config/cfu-counting/litellm.env; set +a
    uv run --python 3.12 --with pandas --with matplotlib --with pillow --with requests \
        python scripts/extra/vlm_count.py all

Zugangsdaten nur aus der Umgebung (LITELLM_BASE_URL, LITELLM_API_KEY); der Key wird nirgends
gespeichert oder ausgegeben. Bilder: Umgebungsvariable CFU_LOWRES_DIR oder Standardpfad unten.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from cfu.data.schema import DENSITY_LABELS  # noqa: E402
from cfu.metrics import metrics_by_group, regression_metrics  # noqa: E402

OUT = REPO / "experiments" / "extra" / "vlm"
SPLIT_CSV = REPO / "data" / "splits" / "grouped_v1.csv"
IMG_DIR = Path(os.environ.get(
    "CFU_LOWRES_DIR", "/Users/stirlingmuholland/Apps/deepLearning-cfu-counting/data/raw/agar_lowres_1024"
)) / "images"

SEED = 42
# Val lower-res hat nur 3 Schalen-Gruppen mit >100 Kolonien: alle nehmen, Rest gleichmässig verteilen,
# damit jede Dichteklasse genug Bilder für einen eigenen MAE hat (bewusst nicht proportional).
PER_BIN = {"0": 11, "1-10": 12, "11-50": 12, "51-100": 12, ">100": 3}

MODELS = ["gpt-6.1-sol", "azure_ai/claude-haiku-5-5"]
CNN_RUNS = {"E00_baseline_cscs": "CNN Baseline (E00)", "E16_density_r50": "CNN Dichtekarte (E16)"}

# Fester Prompt (Englisch, weil die Modelle so am besten instruiert sind). Nicht ändern, sonst neuer Cache-Ordner.
PROMPT = (
    "You are a microbiology lab assistant. The image shows a Petri dish with agar, photographed from above. "
    "Count the bacterial colonies (colony-forming units) on the agar. Count every visible colony exactly once, "
    "including very small colonies and colonies near the rim of the dish. Touching colonies count separately "
    "if they can be distinguished. Do NOT count air bubbles, scratches, dust, reflections, defects or cracks "
    "in the agar, the dish rim, labels or any writing. If there are no colonies, the count is 0. "
    'Respond with only a JSON object of the form {"count": <integer>} and nothing else.'
)


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


# ---------------------------------------------------------------- sample
def sample() -> pd.DataFrame:
    s = pd.read_csv(SPLIT_CSV)
    val = s[(s["split"] == "val") & (s["subset"] == "lowres")]
    assert (val["split"] == "val").all()
    rng = np.random.default_rng(SEED)
    # höchstens ein Bild pro Schalen-Gruppe (zufällig gewählt)
    val = val.sample(frac=1.0, random_state=SEED).drop_duplicates("dish_group")
    parts = []
    for b, k in PER_BIN.items():
        pool = val[val["density_bin"] == b]
        idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        parts.append(pool.iloc[np.sort(idx)])
    smp = pd.concat(parts)[["image_id", "density_bin", "species", "dish_group", "n_colonies"]]
    smp = smp.rename(columns={"n_colonies": "y_true"}).reset_index(drop=True)
    assert smp["dish_group"].is_unique and len(smp) == sum(PER_BIN.values())
    OUT.mkdir(parents=True, exist_ok=True)
    smp.to_csv(OUT / "sample.csv", index=False)
    print(f"Stichprobe: {len(smp)} Bilder", smp["density_bin"].value_counts().to_dict())
    return smp


# ---------------------------------------------------------------- count
def parse_count(text: str | None) -> int | None:
    if not text:
        return None
    m = re.search(r'"count"\s*:\s*(-?\d+)', text)
    if m:
        return int(m.group(1))
    m = re.search(r"-?\d+", text)
    return int(m.group(0)) if m else None


def raw_dir(model: str, rep: int = 1) -> Path:
    """Cache-Ordner; Wiederholungsläufe (rep > 1) in eigenem Ordner, um die Laufschwankung zu messen."""
    return OUT / "raw" / (slug(model) + (f"__r{rep}" if rep > 1 else ""))


def ask(model: str, image_id: int, base: str, key: str, rep: int = 1) -> dict:
    import requests

    path = raw_dir(model, rep) / f"{image_id}.json"
    if path.exists():
        return json.loads(path.read_text())
    img = base64.b64encode((IMG_DIR / f"{image_id}.jpg").read_bytes()).decode()
    body = {
        "model": model,
        # temperature 0 wird von beiden Modellen abgelehnt (nur 1 erlaubt) -> Standard des Modells
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
        ]}],
    }
    last = None
    for attempt in range(3):
        t0 = time.time()
        try:
            r = requests.post(f"{base}/v1/chat/completions", json=body, timeout=600,
                              headers={"Authorization": f"Bearer {key}"})
        except requests.RequestException as e:  # Netzwerkfehler: kurz warten, nochmals
            last = str(e)
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code != 200:
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            time.sleep(5 * (attempt + 1))
            continue
        j = r.json()
        content = j["choices"][0]["message"].get("content")
        rec = {
            "image_id": int(image_id), "model": model, "model_returned": j.get("model"),
            "content": content, "count": parse_count(content), "usage": j.get("usage"),
            "cost_usd": r.headers.get("x-litellm-response-cost"), "seconds": round(time.time() - t0, 2),
            "attempt": attempt + 1, "rep": rep, "prompt": PROMPT, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if rec["count"] is None and attempt < 2:
            last = f"nicht lesbar: {content!r}"
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1))
        return rec
    raise RuntimeError(f"{model} {image_id}: {last}")


def count(models: list[str], workers: int, rep: int = 1) -> None:
    base = os.environ["LITELLM_BASE_URL"].rstrip("/")
    key = os.environ["LITELLM_API_KEY"]
    smp = pd.read_csv(OUT / "sample.csv")
    for model in models:
        jobs = list(smp["image_id"])
        with ThreadPoolExecutor(workers) as ex:
            futs = {i: ex.submit(ask, model, i, base, key, rep) for i in jobs}
            errors = 0
            for i, f in futs.items():
                try:
                    rec = f.result()
                    print(f"{model:28s} {i:6d} -> {rec['count']}")
                except Exception as e:  # einzelnes Bild fehlgeschlagen, später erneut aufrufen
                    errors += 1
                    print(f"FEHLER {e}"[:300])
        print(f"{model}: {len(jobs) - errors}/{len(jobs)} fertig")


# ---------------------------------------------------------------- analyze
def analyze(models: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    smp = pd.read_csv(OUT / "sample.csv")
    df = smp.copy()
    names = {}
    for run, label in CNN_RUNS.items():
        p = pd.read_csv(REPO / "experiments" / "runs" / run / "val_predictions.csv")[["image_id", "y_true", "y_pred"]]
        p = p.rename(columns={"y_true": f"_t_{run}", "y_pred": run})
        df = df.merge(p, on="image_id", how="left")
        assert df[run].notna().all(), f"{run}: Vorhersagen fehlen"
        assert np.allclose(df[f"_t_{run}"], df["y_true"], atol=0.01), f"{run}: wahre Zahl weicht ab"
        df = df.drop(columns=f"_t_{run}")
        names[run] = label
    usage = {}
    for model in models:
        recs = [json.loads((raw_dir(model) / f"{i}.json").read_text()) for i in smp["image_id"]]
        df[model] = [r["count"] for r in recs]
        names[model] = model.split("/")[-1]
        tok_in = sum((r["usage"] or {}).get("prompt_tokens", 0) for r in recs)
        tok_out = sum((r["usage"] or {}).get("completion_tokens", 0) for r in recs)
        costs = [float(r["cost_usd"]) for r in recs if r.get("cost_usd") not in (None, "", "None")]
        usage[model] = {"model_returned": sorted({r["model_returned"] for r in recs}),
                        "prompt_tokens": tok_in, "completion_tokens": tok_out,
                        "cost_usd_proxy": round(sum(costs), 4) if costs else None,
                        "seconds_mean": round(float(np.mean([r["seconds"] for r in recs])), 1)}
        # Wiederholungslauf (falls vollständig): gleiche Bilder, gleicher Prompt, zweite Anfrage
        r2 = [raw_dir(model, 2) / f"{i}.json" for i in smp["image_id"]]
        if all(f.exists() for f in r2):
            df[f"{model}__r2"] = [json.loads(f.read_text())["count"] for f in r2]
            usage[model]["cost_usd_proxy_r2"] = round(sum(float(json.loads(f.read_text())["cost_usd"] or 0) for f in r2), 4)
    cols = list(CNN_RUNS) + models
    df.to_csv(OUT / "predictions.csv", index=False, float_format="%.2f")

    overall, by_bin = {}, {}
    for c in cols:
        m = regression_metrics(df["y_true"], df[c])
        overall[c] = {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}
        g = metrics_by_group(df.assign(y_pred=df[c]), "density_bin")
        by_bin[c] = {r["density_bin"]: {"n": int(r["n"]), "mae": round(r["mae"], 2), "bias": round(r["bias"], 2),
                                         "smape": round(r["smape"], 1)} for _, r in g.iterrows()}
    # Faire Zusatzsichten: (a) CNN-Vorhersagen auf ganze Zahlen gerundet (die LLMs antworten ganzzahlig;
    # bei leeren Platten macht 0.02 statt 0 sonst 200 % sMAPE), (b) ohne leere Platten.
    rounded = {c: {k: round(v, 3) if isinstance(v, float) else v
                   for k, v in regression_metrics(df["y_true"], df[c].round()).items()} for c in cols}
    nz = df[df["y_true"] > 0]
    non_empty = {c: {k: round(v, 3) if isinstance(v, float) else v
                     for k, v in regression_metrics(nz["y_true"], nz[c].round()).items()} for c in cols}
    repeat = {}
    for model in models:
        if f"{model}__r2" in df:
            m2 = regression_metrics(df["y_true"], df[f"{model}__r2"])
            repeat[model] = {"mae_run2": round(m2["mae"], 3), "smape_run2": round(m2["smape"], 2),
                             "bias_run2": round(m2["bias"], 3),
                             "mean_abs_diff_run1_run2": round(float((df[model] - df[f"{model}__r2"]).abs().mean()), 3),
                             "identical_share_pct": round(float((df[model] == df[f"{model}__r2"]).mean() * 100), 1)}
    # Gepaartes Bootstrap (Bilder ziehen, Seed 42): KI der MAE-Differenz LLM minus CNN, CNN gerundet
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(df), size=(2000, len(df)))
    ae = {c: (df[c].round() - df["y_true"]).abs().to_numpy() for c in cols}
    bootstrap = {}
    for model in models:
        for run in CNN_RUNS:
            d = ae[model][idx].mean(axis=1) - ae[run][idx].mean(axis=1)
            bootstrap[f"{names[model]} - {run}"] = {
                "mae_diff": round(float(ae[model].mean() - ae[run].mean()), 3),
                "ci95": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]}
    meta = {"n": len(df), "seed": SEED, "per_bin": PER_BIN, "prompt": PROMPT, "models": usage,
            "note": "Stichprobe nicht proportional zur Val-Verteilung (dichte Klassen übervertreten)."}
    (OUT / "metrics.json").write_text(json.dumps({"overall": overall, "overall_rounded": rounded, "non_empty_rounded": non_empty,
                                                  "by_density": by_bin, "repeat_run": repeat, "bootstrap_mae_diff": bootstrap, "meta": meta},
                                                 indent=1, ensure_ascii=False))

    colors = {"E00_baseline_cscs": "#7f7f7f", "E16_density_r50": "#1f77b4",
              MODELS[0]: "#d62728", MODELS[1]: "#ff7f0e"}
    markers = {"E00_baseline_cscs": "s", "E16_density_r50": "o", MODELS[0]: "^", MODELS[1]: "v"}

    # Plot 1: wahr gegen vorhergesagt (log1p-Achsen, damit dünne Platten sichtbar bleiben)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    mx = max(df["y_true"].max(), df[cols].max().max()) * 1.1
    ax.plot([0, mx], [0, mx], color="k", lw=0.8, ls="--", label="perfekt")
    for c in cols:
        ax.scatter(df["y_true"], df[c], s=28, alpha=0.75, marker=markers.get(c, "o"), color=colors.get(c),
                   label=f"{names[c]} (MAE {overall[c]['mae']:.1f})")
    ax.set_xscale("symlog", linthresh=10); ax.set_yscale("symlog", linthresh=10)
    ax.set_xlim(-0.5, mx); ax.set_ylim(-0.5, mx)
    ax.set_xlabel("wahre Koloniezahl"); ax.set_ylabel("vorhergesagte Koloniezahl")
    ax.set_title(f"Vision-LLMs gegen CNN, {len(df)} Val-Bilder (lower-res)")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "scatter_true_vs_pred.png", dpi=150); plt.close(fig)

    # Plot 2: MAE pro Dichteklasse
    bins = [b for b in DENSITY_LABELS if b in set(df["density_bin"])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.8 / len(cols)
    for k, c in enumerate(cols):
        vals = [by_bin[c][b]["mae"] for b in bins]
        ax.bar(np.arange(len(bins)) + (k - (len(cols) - 1) / 2) * w, vals, w, color=colors.get(c), label=names[c])
    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels([f"{b}\n(n={by_bin[cols[0]][b]['n']})" for b in bins])
    ax.set_xlabel("Dichteklasse (wahre Koloniezahl)"); ax.set_ylabel("MAE (Kolonien)")
    ax.set_yscale("log"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("MAE pro Dichteklasse (log-Achse)")
    fig.tight_layout(); fig.savefig(OUT / "mae_by_density.png", dpi=150); plt.close(fig)

    # Plot 3: Beispielbilder, je eins aus 1-10, 11-50, 51-100, >100 (grösster LLM-Fehler der Klasse)
    df["llm_err"] = df[models].sub(df["y_true"], axis=0).abs().max(axis=1)
    ex = [df[df["density_bin"] == b].sort_values("llm_err").iloc[-1] for b in ["1-10", "11-50", "51-100", ">100"]
          if (df["density_bin"] == b).any()]
    fig, axes = plt.subplots(1, len(ex), figsize=(4.2 * len(ex), 5.2))
    for ax, r in zip(np.atleast_1d(axes), ex):
        ax.imshow(Image.open(IMG_DIR / f"{int(r['image_id'])}.jpg")); ax.axis("off")
        lines = [f"Bild {int(r['image_id'])}, wahr: {int(r['y_true'])}"]
        lines += [f"{names[c]}: {r[c]:.0f}" for c in cols]
        ax.set_title("\n".join(lines), fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "examples.png", dpi=110, bbox_inches="tight"); plt.close(fig)

    pd.set_option("display.width", 200)
    print(pd.DataFrame(overall).T[["mae", "smape", "bias", "acc_within_3_or_10pct", "r2"]])
    print("CNN gerundet:\n", pd.DataFrame(rounded).T[["mae", "smape", "bias", "acc_within_3_or_10pct"]])
    print("ohne leere Platten (gerundet):\n", pd.DataFrame(non_empty).T[["mae", "smape", "bias", "acc_within_3_or_10pct", "n"]])
    print("Bootstrap:", json.dumps(bootstrap, indent=1))
    print("Wiederholungslauf:", json.dumps(repeat, indent=1))
    print(pd.DataFrame({names[c]: {b: by_bin[c][b]["mae"] for b in bins} for c in cols}))
    print(json.dumps(usage, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sample", "count", "analyze", "all"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rep", type=int, default=1, help="Wiederholungslauf-Nummer (eigener Cache)")
    a = ap.parse_args()
    if a.step in ("sample", "all"):
        sample()
    if a.step in ("count", "all"):
        count(a.models, a.workers, a.rep)
    if a.step in ("analyze", "all"):
        analyze(a.models)


if __name__ == "__main__":
    main()
