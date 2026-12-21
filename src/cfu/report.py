"""HTML-Report für einen Lauf: Metriken, Lernkurven, Fehler nach Dichte/Spezies, Konfusionsmatrix,
Precision/Recall, Beispielbilder (schlechteste/beste) und die vollständige, sortier- und filterbare Tabelle
aller Val-Vorhersagen (was ist es, was wurde vorhergesagt).

    python scripts/run_report.py --run E00_baseline                 # -> experiments/runs/E00_baseline/report.html
    python scripts/run_report.py --run E00_baseline --image-dir /pfad/zu/agar_lowres_1024/images

Der Report ist eine einzelne HTML-Datei (Bilder eingebettet) und wird mit dem Run-Ordner committet –
jede/r kann ihn im Browser öffnen, ohne Python oder Daten. Ohne --image-dir werden die Bilder aus
prepared_root/<data.prepared>/images gesucht; fehlen sie, entfällt nur der Bild-Abschnitt.
"""
import base64
import html
import io
import json
from pathlib import Path

import pandas as pd
import yaml

from cfu import repo_root
from cfu.data.schema import DENSITY_LABELS
from cfu.metrics import binary_report, classification_report, density_confusion, metrics_by_group, regression_metrics
from cfu.paths import get_path

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;padding:24px;max-width:1200px;margin:auto;color:#222;background:#fafafa}
h1{font-size:1.6em;margin-bottom:0}h2{margin-top:2em;border-bottom:1px solid #ddd;padding-bottom:4px}
.meta{color:#555;font-size:.95em}.kpi{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}
.kpi div{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:10px 16px;min-width:120px}
.kpi b{display:block;font-size:1.5em}.kpi span{color:#666;font-size:.85em}
table{border-collapse:collapse;background:#fff;font-size:.9em}th,td{border:1px solid #e3e3e3;padding:4px 8px;text-align:right}
th{background:#f1f3f5;cursor:pointer;position:sticky;top:0}td:first-child,th:first-child{text-align:left}
.cm td{width:60px;text-align:center}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:8px;text-align:center;font-size:.85em}
.card img{width:100%;border-radius:4px}.bad{color:#b00020}.good{color:#1b7f3b}
.controls{margin:10px 0;display:flex;gap:10px;flex-wrap:wrap}input,select{padding:4px 6px}
.scroll{max-height:520px;overflow:auto;border:1px solid #e3e3e3;background:#fff}
pre{white-space:pre-wrap;background:#fff;border:1px solid #e3e3e3;padding:10px;border-radius:6px;font-size:.85em}
.flex{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start}
"""

JS = """
function sortTable(id, col){const t=document.getElementById(id);const rows=[...t.tBodies[0].rows];
 const asc=t.dataset.sort!==col+'a';t.dataset.sort=col+(asc?'a':'d');
 rows.sort((a,b)=>{const x=a.cells[col].dataset.v??a.cells[col].innerText,y=b.cells[col].dataset.v??b.cells[col].innerText;
 const nx=parseFloat(x),ny=parseFloat(y);const c=(!isNaN(nx)&&!isNaN(ny))?nx-ny:String(x).localeCompare(String(y));return asc?c:-c;});
 rows.forEach(r=>t.tBodies[0].appendChild(r));}
function filterTable(){const q=document.getElementById('q').value.toLowerCase();const sp=document.getElementById('fsp').value;const dn=document.getElementById('fdn').value;
 let n=0;for(const r of document.getElementById('pred').tBodies[0].rows){const ok=(!q||r.innerText.toLowerCase().includes(q))&&(!sp||r.dataset.sp===sp)&&(!dn||r.dataset.dn===dn);
 r.style.display=ok?'':'none';if(ok)n++;}document.getElementById('cnt').innerText=n+' Zeilen';}
"""


def b64_image(path: Path, max_side: int = 320) -> str | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    if not path.exists():
        return None
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def b64_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def df_table(df: pd.DataFrame, tid: str, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    head = "".join(f"<th onclick=\"sortTable('{tid}',{i})\">{html.escape(str(c))}</th>" for i, c in enumerate(cols))
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"<td data-v='{v}'>{'' if pd.isna(v) else floatfmt.format(v)}</td>")
            else:
                cells.append(f"<td>{html.escape(str(v))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table id='{tid}'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def confusion_html(cm: pd.DataFrame) -> str:
    vals = cm.to_numpy(dtype=float)
    out = ["<table class='cm'><tr><th>wahr \\ vorhergesagt</th>" + "".join(f"<th>{c}</th>" for c in cm.columns) + "</tr>"]
    for i, idx in enumerate(cm.index):
        row_sum = max(vals[i].sum(), 1)
        cells = []
        for j in range(cm.shape[1]):
            share = vals[i, j] / row_sum
            bg = f"rgba(31,119,180,{0.1 + 0.8 * share:.2f})" if vals[i, j] else "#fff"
            color = "#fff" if share > 0.55 else "#222"
            cells.append(f"<td style='background:{bg};color:{color}'>{int(vals[i, j])}</td>")
        out.append(f"<tr><th>{idx}</th>{''.join(cells)}</tr>")
    out.append("</table>")
    return "".join(out)


def journal_entry(run: str) -> str:
    p = repo_root() / "experiments" / "JOURNAL.md"
    if not p.exists():
        return ""
    t = p.read_text(encoding="utf-8")
    marker = f"<!-- run:{run} -->"
    if marker not in t:
        return ""
    start = t.rfind("\n## ", 0, t.index(marker))
    nxt = t.find("\n## ", t.index(marker))
    return t[start:nxt if nxt >= 0 else None].strip()


def build_report(run: str, image_dir: Path | None = None, n_worst: int = 8, n_best: int = 4) -> Path:
    run_dir = repo_root() / "experiments" / "runs" / run
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    df = pd.read_csv(run_dir / "val_predictions.csv", dtype={"image_id": str})
    hist = pd.read_csv(run_dir / "history.csv") if (run_dir / "history.csv").exists() else None
    if image_dir is None:
        image_dir = get_path("prepared_root") / cfg["data"]["prepared"] / "images"

    m = regression_metrics(df["y_true"], df["y_pred"])
    rep = classification_report(df["y_true"], df["y_pred"]).round(3)
    cm = density_confusion(df["y_true"], df["y_pred"])
    emp = binary_report(df["y_true"], df["y_pred"], "empty")
    cnt = binary_report(df["y_true"], df["y_pred"], "countable")
    by_density = metrics_by_group(df, "density_bin").round(2)
    by_species = metrics_by_group(df, "species").round(2) if df["species"].nunique() > 1 else None
    by_bg = metrics_by_group(df, "background").round(2) if "background" in df.columns and df["background"].nunique() > 1 else None

    h = [f"<!doctype html><html lang='de'><head><meta charset='utf-8'><title>{run} – Report</title><style>{CSS}</style></head><body>"]
    h.append(f"<h1>{html.escape(run)}</h1><div class='meta'>{html.escape(cfg.get('description') or '')}</div>")
    h.append(f"<p class='meta'>Autor {html.escape(str(cfg.get('author') or '?'))} · {html.escape(str(summary.get('finished', '')))} · "
             f"Split {html.escape(Path(cfg['data']['split_file']).name)} · Subsets {html.escape(str(cfg['data'].get('subsets')))} · "
             f"{html.escape(cfg['model']['arch'])} (pretrained={cfg['model'].get('pretrained', True)}, freeze={cfg['model'].get('freeze_backbone', False)}) · "
             f"{cfg['data']['input_size']} px · Ziel {cfg['data'].get('target', 'log1p')} · Loss {cfg['train'].get('loss', 'l1')} · Augment {cfg['data'].get('augment', True)} · "
             f"lr {cfg['train']['lr']} · Batch {cfg['train']['batch_size']} · beste Epoche {summary.get('best_epoch', '?')}/{summary.get('epochs_run', '?')} · "
             f"{summary.get('minutes', '?')} min auf {html.escape(str(summary.get('device', '?')))}</p>")
    if cfg.get("hypothesis"):
        h.append(f"<p><b>Hypothese:</b> {html.escape(' '.join(str(cfg['hypothesis']).split()))}</p>")

    h.append("<div class='kpi'>" + "".join(
        f"<div><b>{v}</b><span>{k}</span></div>" for k, v in [
            ("MAE (Kolonien)", f"{m['mae']:.2f}"), ("RMSE", f"{m['rmse']:.2f}"), ("sMAPE", f"{m['smape']:.1f} %"),
            ("R²", f"{m['r2']:.3f}"), ("Bias", f"{m['bias']:+.2f}"), ("innerhalb ±3 / ±10 %", f"{m['acc_within_3_or_10pct']:.1f} %"),
            ("Val-Bilder", f"{m['n']}")]) + "</div>")

    h.append("<h2>Lernkurven</h2><div class='flex'>")
    for name in ("learning_curves.png", "pred_vs_true.png"):
        src = b64_file(run_dir / "plots" / name)
        if src:
            h.append(f"<img src='{src}' style='max-width:620px;width:100%'>")
    h.append("</div>")
    if hist is not None:
        h.append("<details><summary>Verlauf pro Epoche (Tabelle)</summary>" + df_table(hist.round(4), "hist", "{:.4g}") + "</details>")

    h.append("<h2>Fehler nach Dichteklasse</h2><p class='meta'>Relative Fehler (sMAPE) zählen für die Verdünnungsreihe; Bias &lt; 0 = Unterzählung.</p>")
    h.append(df_table(by_density, "dens"))
    if by_species is not None:
        h.append("<h2>Fehler nach Spezies</h2>" + df_table(by_species, "spec"))
    if by_bg is not None:
        h.append("<h2>Fehler nach Hintergrund</h2>" + df_table(by_bg, "bg"))

    h.append("<h2>Klassifikations-Sicht</h2><div class='flex'><div><h3>Konfusionsmatrix Dichteklassen</h3>" + confusion_html(cm) + "</div>")
    h.append("<div><h3>Precision / Recall pro Dichteklasse</h3>" + df_table(rep, "rep", "{:.3f}") + "</div></div>")
    h.append("<h3>Ja/Nein-Fragen aus dem Labor</h3><table><tr><th>Frage</th><th>Sensitivität</th><th>Spezifität</th><th>Precision</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th></tr>")
    for lab, b in [("Platte leer? (0 Kolonien)", emp), ("Zahl im zählbaren Bereich 25–250?", cnt)]:
        h.append(f"<tr><td>{lab}</td><td>{b['sensitivity']:.3f}</td><td>{b['specificity']:.3f}</td><td>{b['precision']:.3f}</td>"
                 f"<td>{b['tp']}</td><td>{b['fp']}</td><td>{b['fn']}</td><td>{b['tn']}</td></tr>")
    h.append("</table>")

    worst = df.sort_values("abs_error", ascending=False).head(n_worst)
    best = df[df["y_true"] > 0].sort_values("abs_error").head(n_best)
    cards = []
    for title, sub, cls in [("Schlechteste Vorhersagen", worst, "bad"), ("Beste Vorhersagen (Zahl > 0)", best, "good")]:
        items = []
        for _, r in sub.iterrows():
            src = b64_image(Path(image_dir) / f"{r['image_id']}.jpg")
            img = f"<img src='{src}'>" if src else "<div class='meta'>(Bild nicht verfügbar)</div>"
            items.append(f"<div class='card'>{img}<div><b>{r['image_id']}</b> · {html.escape(str(r.get('species', '')))}<br>"
                         f"wahr <b>{r['y_true']:.0f}</b> · vorhergesagt <b class='{cls}'>{r['y_pred']:.1f}</b> · Fehler {r['abs_error']:.1f}</div></div>")
        cards.append(f"<h3>{title}</h3><div class='grid'>{''.join(items)}</div>")
    h.append("<h2>Beispiele</h2>" + "".join(cards))

    h.append("<h2>Alle Val-Vorhersagen</h2><div class='controls'><input id='q' placeholder='Suche (ID, Spezies …)' oninput='filterTable()'>")
    h.append("<select id='fsp' onchange='filterTable()'><option value=''>alle Spezies</option>" + "".join(
        f"<option>{html.escape(str(s))}</option>" for s in sorted(df['species'].dropna().unique())) + "</select>")
    h.append("<select id='fdn' onchange='filterTable()'><option value=''>alle Dichteklassen</option>" + "".join(
        f"<option>{d}</option>" for d in DENSITY_LABELS if d in set(df['density_bin'])) + "</select><span id='cnt' class='meta'></span></div>")
    show = [c for c in ["image_id", "species", "background", "subset", "density_bin", "y_true", "y_pred", "abs_error"] if c in df.columns]
    body = []
    for _, r in df.sort_values("abs_error", ascending=False).iterrows():
        cells = []
        for c in show:
            v = r[c]
            cells.append(f"<td data-v='{v}'>{v:.2f}</td>" if isinstance(v, float) else f"<td>{html.escape(str(v))}</td>")
        body.append(f"<tr data-sp='{html.escape(str(r.get('species', '')))}' data-dn='{r['density_bin']}'>{''.join(cells)}</tr>")
    head = "".join(f"<th onclick=\"sortTable('pred',{i})\">{c}</th>" for i, c in enumerate(show))
    h.append(f"<div class='scroll'><table id='pred'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>")
    h.append("<p class='meta'>Klick auf eine Spaltenüberschrift sortiert. y_pred = Vorhersage in Kolonien (zurücktransformiert), abs_error = |y_pred − y_true|.</p>")

    je = journal_entry(run)
    if je:
        h.append("<h2>Journal-Eintrag</h2><pre>" + html.escape(je) + "</pre>")
    h.append(f"<script>{JS}</script><script>filterTable()</script></body></html>")
    out = run_dir / "report.html"
    out.write_text("".join(h), encoding="utf-8")
    return out
