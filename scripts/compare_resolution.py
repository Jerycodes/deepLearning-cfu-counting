"""Reproduzierbarer E00/E02-Vergleich ohne PyTorch und ohne Testauswertung.

python scripts/compare_resolution.py --images <agar_lowres_1024/images>
"""
from pathlib import Path
import argparse
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cfu.metrics import regression_metrics, metrics_by_group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path)
    args = parser.parse_args()
    out = ROOT / 'experiments/comparisons/E00_vs_E02_res224'
    out.mkdir(parents=True, exist_ok=True)
    runs = ['E00_baseline', 'E02_res224']
    tables, histories, metrics = {}, {}, []
    split = pd.read_csv(ROOT / 'data/splits/grouped_v1.csv', dtype={'image_id': str})
    val_ids = set(split.loc[split['split'] == 'val', 'image_id'])
    for run in runs:
        folder = ROOT / 'experiments/runs' / run
        tab = pd.read_csv(folder / 'val_predictions.csv', dtype={'image_id': str})
        assert tab['image_id'].is_unique and set(tab['image_id']) <= val_ids
        tab['abs_error'] = abs(tab['y_pred'] - tab['y_true'])
        tab['error'] = tab['y_pred'] - tab['y_true']
        tables[run] = tab
        histories[run] = pd.read_csv(folder / 'history.csv')
        m = regression_metrics(tab.y_true, tab.y_pred)
        saved = json.loads((folder / 'summary.json').read_text())
        assert abs(m['mae'] - saved['val_mae']) < 0.0001
        metrics.append({'run': run, **m, 'minutes': saved['minutes']})
        for group in ['density_bin', 'species']:
            metrics_by_group(tab, group).to_csv(out / f'{run}_{group}.csv', index=False)
    paired = tables[runs[0]][['image_id', 'y_true', 'y_pred', 'abs_error', 'density_bin', 'species']].merge(
        tables[runs[1]][['image_id', 'y_true', 'y_pred', 'abs_error']], on='image_id', suffixes=('_384', '_224'), validate='one_to_one')
    assert len(paired) == len(tables[runs[0]]) == len(tables[runs[1]]) == 621
    assert np.allclose(paired.y_true_384, paired.y_true_224)
    paired['delta_abs_error'] = paired.abs_error_224 - paired.abs_error_384
    paired.sort_values('delta_abs_error', ascending=False).to_csv(out / 'paired_predictions.csv', index=False)
    overall = pd.DataFrame(metrics)
    overall.to_csv(out / 'metrics_recomputed.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for run, label in zip(runs, ['384 px (E00)', '224 px (E02)']):
        h = histories[run]
        axes[0].plot(h.epoch, h.val_mae, label=label)
        axes[1].plot(h.epoch, h.train_loss, label=label + ' Train')
        axes[1].plot(h.epoch, h.val_loss, '--', label=label + ' Val')
        axes[2].scatter(tables[run].y_true, tables[run].y_pred, s=12, alpha=.45, label=label)
    axes[0].set(xlabel='Epoche', ylabel='Val-MAE (Kolonien)', title='Validierungsfehler')
    axes[1].set(xlabel='Epoche', ylabel='L1 auf log1p-Ziel', title='Trainings- und Validierungs-Loss')
    axes[2].plot([0, 225], [0, 225], 'k--', linewidth=1)
    axes[2].set(xlabel='Wahre Koloniezahl', ylabel='Vorhersage', title='Vorhersagen auf identischen Bildern')
    for ax in axes: ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out / 'comparison.png', dpi=160); plt.close(fig)
    worst = paired.sort_values(['abs_error_224', 'image_id'], ascending=[False, True]).head(6)
    worst.to_csv(out / 'worst_224.csv', index=False)
    if args.images:
        fig, axes = plt.subplots(2, 3, figsize=(12, 9))
        for ax, (_, row) in zip(axes.flat, worst.iterrows()):
            path = args.images / f'{row.image_id}.jpg'
            assert path.is_file(), path
            with Image.open(path) as image: ax.imshow(image)
            ax.set_title(f'{row.image_id} | {row.species}\nWahr {row.y_true_384:.0f}; 384 px {row.y_pred_384:.1f}; 224 px {row.y_pred_224:.1f}', fontsize=9)
            ax.axis('off')
        fig.tight_layout(); fig.savefig(out / 'worst_images.png', dpi=130); plt.close(fig)
    density = paired.groupby('density_bin', sort=False).agg(n=('image_id','size'), MAE_384=('abs_error_384','mean'), MAE_224=('abs_error_224','mean'), delta=('delta_abs_error','mean')).reset_index()
    density.to_csv(out / 'density_comparison.csv', index=False)
    by_species = paired.groupby('species').agg(n=('image_id','size'), MAE_384=('abs_error_384','mean'), MAE_224=('abs_error_224','mean')).reset_index()
    by_species.to_csv(out / 'species_comparison.csv', index=False)
    # Deskriptive Paaranalyse, keine Unabhängigkeits-/Signifikanzannahme über Schalen oder Trainingsseeds.
    stats = {'n':len(paired), 'better_224':int((paired.delta_abs_error < 0).sum()),
             'worse_224':int((paired.delta_abs_error > 0).sum()), 'mean_delta':float(paired.delta_abs_error.mean())}
    (out / 'paired_summary.json').write_text(json.dumps(stats, indent=2))
    html = '''<!doctype html><html lang="de"><meta charset="utf-8"><title>CFU: Auflösungsvergleich</title>
    <style>body{font:16px/1.55 system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#182638}img{max-width:100%}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px;border-bottom:1px solid #ccc;text-align:right}h1,h2{color:#143d5a}.note{background:#eef4f8;padding:16px}</style>
    <h1>224 statt 384 Pixel: weniger Rechenzeit, höherer Zählfehler</h1>
    <p>Vergleich von E00 und E02 auf denselben 621 Validierungsbildern. MAE, RMSE, sMAPE, R² und Bias wurden aus den Vorhersagen neu berechnet. Das Testset wurde nicht ausgewertet.</p>
    <p>MAE steigt um 11,1 %, RMSE um 17,5 %. sMAPE steigt von 14,19 % auf 19,25 %. Die gemessene Laufzeit sinkt um 19,3 %; unterschiedliche Colab-Auslastung kann den Zeitvergleich beeinflussen.</p>'''
    html += overall[['run','mae','rmse','smape','r2','bias','minutes']].to_html(index=False, float_format=lambda v:f'{v:.4f}')
    html += '<h2>Lernkurven und Vorhersagen</h2><img src="comparison.png"><p>Die beste Validierungsepoche liegt bei E00 bei 17 und bei E02 bei 19. Training enthält Augmentation und Dropout; die Validierung nicht. Ein niedrigerer Val-Loss als Train-Loss beweist deshalb keine bessere Generalisierung.</p>'
    html += '<h2>Fehler nach Dichte</h2>'+density.to_html(index=False,float_format=lambda v:f'{v:.3f}')
    html += '<p>Der grösste absolute MAE-Anstieg liegt bei >100 Kolonien. Diese Gruppe hat nur drei Bilder und erlaubt keine belastbare Verallgemeinerung. Auch bei 1–10 Kolonien steigt der Fehler; weniger erkennbare Details sind eine mögliche, noch nicht nachgewiesene Erklärung.</p>'
    html += '<h2>Fehler nach Spezies</h2>'+by_species.to_html(index=False,float_format=lambda v:f'{v:.3f}')
    html += f'<p>224 Pixel ergeben bei {stats["better_224"]} Bildern einen kleineren und bei {stats["worse_224"]} Bildern einen grösseren absoluten Fehler. Dies ist eine deskriptive Paaranalyse.</p>'
    if args.images: html += '<h2>Sechs grösste Fehler bei 224 Pixeln</h2><img src="worst_images.png"><p>Die Bilder wurden nach absolutem E02-Fehler ausgewählt. Sichtbare Dichte, Überlagerung, Mischkulturen und Hintergrund sind mögliche Einflussfaktoren; aus den Fehlerbildern allein folgt keine kausale Erklärung.</p>'
    html += '<div class="note"><b>Grenzen:</b> Ein Trainingsseed je Modell; keine Signifikanzbehauptung. Kleine Untergruppen und unterschiedliche Laufzeitumgebung. Fehlerbilder ersetzen keine Grad-CAM-Analyse. Grad-CAM, eigenes CNN, weitere Faktoren und finaler Test sind noch offen.</div></html>'
    (out / 'report.html').write_text(html, encoding='utf-8')
    print(overall[['run','mae','rmse','smape','r2']].to_string(index=False))
    print('Bericht:',out / 'report.html')


if __name__ == '__main__':
    main()
