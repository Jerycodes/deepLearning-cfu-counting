"""Gepaarte Val-MAE-Differenzen mit Resampling ganzer Petrischalen-Gruppen.

Keine neue Testauswertung; Intervalle gelten für diese trainierten Modelle,
nicht für Unsicherheit über zukünftige Trainingsseeds.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    reference = 'E00_baseline_cscs'
    base = pd.read_csv(ROOT/f'experiments/runs/{reference}/val_predictions.csv',dtype={'image_id':str})
    split = pd.read_csv(ROOT/'data/splits/grouped_v1.csv',dtype={'image_id':str})
    val_ids = set(split.loc[split.split=='val','image_id'])
    assert set(base.image_id) <= val_ids
    result = []
    candidates=['E03_no_augment','E06_loss_mse','E02_res512','E16_density_r50','E08_small_cnn','E08_small_cnn_katharina']
    for run in candidates:
        table=pd.read_csv(ROOT/f'experiments/runs/{run}/val_predictions.csv',dtype={'image_id':str})
        merged=base[['image_id','y_true','y_pred']].merge(table[['image_id','y_true','y_pred']],on='image_id',suffixes=('_ref','_run'),validate='one_to_one')
        assert len(merged)==621 and np.allclose(merged.y_true_ref,merged.y_true_run)
        merged=merged.merge(split[['image_id','dish_group']],on='image_id',validate='one_to_one')
        merged['difference']=abs(merged.y_pred_run-merged.y_true_run)-abs(merged.y_pred_ref-merged.y_true_ref)
        g=merged.groupby('dish_group').difference.agg(['sum','count'])
        rng=np.random.default_rng(42)
        draws=rng.integers(0,len(g),size=(2000,len(g)))
        boot=g['sum'].to_numpy()[draws].sum(axis=1)/g['count'].to_numpy()[draws].sum(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        result.append({'run':run,'reference':reference,'n_images':len(merged),'n_dish_groups':len(g),
                       'delta_mae':merged.difference.mean(),'ci95_low':lo,'ci95_high':hi,'bootstrap_repetitions':2000})
    output=ROOT/'experiments/extended_bonus'
    output.mkdir(exist_ok=True)
    pd.DataFrame(result).to_csv(output/'grouped_bootstrap.csv',index=False)
    print(pd.DataFrame(result).to_string(index=False))


if __name__=='__main__':
    main()
