"""W07-Erweiterung auf drei festgelegten Val-Bildern, ohne Training/Testzugriff.

python scripts/extended_explainability.py --images <agar_lowres_1024/images>
"""
import argparse
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cfu.evaluate import load_run
from cfu.data.dataset import build_transforms
from cfu.explain import GradCAM, integrated_gradients, occlusion_map
from cfu.metrics import regression_metrics, binary_report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--groups-only', action='store_true', help='Nur Untergruppentabellen aktualisieren.')
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    run = 'E08_small_cnn_katharina'
    cfg, model, folder, device = load_run(run, torch.device('cpu'))
    nv = cfg['data']['normalize_values']
    transform = build_transforms(cfg, False, mean=nv['mean'], std=nv['std'])
    output = ROOT/'experiments/extended_bonus'
    output.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(folder/'val_predictions.csv', dtype={'image_id':str}).set_index('image_id')
    split = pd.read_csv(ROOT/'data/splits/grouped_v1.csv', dtype={'image_id':str})
    val_ids = set(split.loc[split['split']=='val','image_id'])
    # Bereits vor dieser Zusatzanalyse festgelegt: gut / dichte Mischkultur / Beleuchtungs-Ausreisser.
    ids = [] if args.groups_only else ['16129', '15346', '13358']
    assert set(ids) <= val_ids
    info = []
    cam = GradCAM(model)
    try:
        for image_id in ids:
            print('Bild', image_id, flush=True)
            with Image.open(args.images/f'{image_id}.jpg') as source:
                image = source.convert('RGB')
            x = transform(image).unsqueeze(0)
            with torch.no_grad():
                logpred = float(model(x).item())
            count = float(np.expm1(logpred))
            assert abs(count - predictions.loc[image_id,'y_pred']) < .05
            gradcam, _ = cam(x)
            blurred = transform(image.filter(ImageFilter.GaussianBlur(radius=16))).unsqueeze(0)
            black = transform(Image.new('RGB', image.size, (0,0,0))).unsqueeze(0)
            explanations = {}
            records = {'image_id':image_id,'true_count':float(predictions.loc[image_id,'y_true']),
                       'prediction_count':count,'target':'log1p(Koloniezahl)',
                       'patch':96,'stride':48,'normalization':nv}
            for name, baseline in [('blur',blurred),('black',black)]:
                print('  Integrated Gradients',name,flush=True)
                attribution, stats = integrated_gradients(model,x,baseline,steps=64)
                if abs(stats['completeness_residual']) > .05*max(abs(stats['output_difference']),.1):
                    attribution, stats = integrated_gradients(model,x,baseline,steps=128)
                explanations['ig_'+name] = attribution[0].sum(0).numpy()
                records['ig_'+name] = stats
            for name,fill in [('mean',0.),('black',None)]:
                print('  Occlusion',name,flush=True)
                if fill is None:
                    # Schwarzer RGB-Füllwert kanalweise im normalisierten Raum.
                    # Die generische Methode akzeptiert hier einen broadcastbaren Tensor.
                    fill=torch.tensor([(0-m)/s for m,s in zip(nv['mean'],nv['std'])]).reshape(3,1,1)
                heat, patch_records = occlusion_map(model,x,patch=96,stride=48,fill=fill,batch_size=4)
                explanations['occlusion_'+name]=heat
                pd.DataFrame(patch_records).to_csv(output/f'{image_id}_occlusion_{name}.csv',index=False)
            np.savez_compressed(output/f'{image_id}_attributions.npz',gradcam=gradcam,**explanations)
            fig, axes=plt.subplots(2,3,figsize=(13,8))
            axes[0,0].imshow(image); axes[0,0].set_title('Original')
            axes[0,1].imshow(image.resize((gradcam.shape[1],gradcam.shape[0]))); axes[0,1].imshow(gradcam,cmap='jet',alpha=.5,vmin=0,vmax=1); axes[0,1].set_title('Grad-CAM (positiv, normiert)')
            entries=[(axes[0,2],'ig_blur','IG: verschwommene Baseline'),(axes[1,0],'ig_black','IG: schwarze Baseline'),
                     (axes[1,1],'occlusion_mean','Occlusion: Trainings-Mittelfarbe'),(axes[1,2],'occlusion_black','Occlusion: schwarzer Patch')]
            for ax,key,title in entries:
                heat=explanations[key]
                limit=max(float(np.quantile(np.abs(heat),.995) if key.startswith('ig_') else np.abs(heat).max()),1e-9)
                im=ax.imshow(heat,cmap='coolwarm',vmin=-limit,vmax=limit)
                ax.set_title(title + (' (P99.5)' if key.startswith('ig_') else ''),fontsize=10)
                fig.colorbar(im,ax=ax,fraction=.04,pad=.03,extend='both' if key.startswith('ig_') else 'neither')
            for ax in axes.flat: ax.axis('off')
            fig.suptitle(f'{image_id}: wahr {records["true_count"]:.0f}, vorhergesagt {count:.2f}; Ziel: log1p-Zahl')
            fig.tight_layout(); fig.savefig(output/f'{image_id}_method_comparison.png',dpi=140); plt.close(fig)
            info.append(records)
    finally:
        cam.close()
    if info:
        (output/'methods.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    # Nicht-personenbezogene Untergruppen: Güte nach Spezies und Dichte, keine demografische Fairnessbehauptung.
    groups=[]
    for name in ['E00_baseline_cscs','E16_density_r50',run]:
        data=pd.read_csv(ROOT/f'experiments/runs/{name}/val_predictions.csv')
        for column in ['species','density_bin']:
            for group, tab in data.groupby(column):
                metrics=regression_metrics(tab.y_true,tab.y_pred)
                # Rücktransformation aus log1p kann 25 als 24.999998 liefern.
                # Kategoriale Kriterien verwenden die ganzzahligen Zähllabels.
                true_count=np.rint(tab.y_true)
                decision=binary_report(true_count,tab.y_pred,'countable')
                groups.append({'run':name,'group_type':column,'group':group,**metrics,
                               'prevalence_countable':float(((true_count>=25)&(true_count<=250)).mean()),
                               'predicted_positive_rate':(decision['tp']+decision['fp'])/decision['n'],
                               'false_positive_rate':1-decision['specificity'],
                               **{'countable_'+k:v for k,v in decision.items()}})
    pd.DataFrame(groups).to_csv(output/'subgroup_metrics.csv',index=False)
    # Konstante Referenz ausschliesslich auf Train fitten.
    labels=pd.read_csv(args.images.parent/'labels.csv',dtype={'image_id':str})
    joined=labels.merge(split[['image_id','split']],on='image_id',validate='one_to_one')
    median=float(joined.loc[joined['split']=='train','n_colonies'].median())
    val=joined.loc[joined['split']=='val','n_colonies']
    naive={'train_median':median,'n_train':int((joined['split']=='train').sum()),'n_val':len(val),
           'val_mae':float((val-median).abs().mean())}
    from cfu.config import load_config
    from cfu.models import build_model
    sizes=[]
    for config_name in ['E00_baseline','E08_small_cnn']:
        architecture=load_config(config_name)
        architecture['model']['pretrained']=False  # nur Parameter zählen, kein Download/Training
        network=build_model(architecture)
        total=sum(p.numel() for p in network.parameters())
        sizes.append({'configuration':config_name,'parameters':total,'fp32_parameter_MiB':4*total/(1024**2)})
        del network
    (output/'reference_and_model_sizes.json').write_text(json.dumps({'constant_baseline':naive,'models':sizes},indent=2)+'\n')
    print('Erweiterte Bonusanalysen gespeichert:',output,flush=True)


if __name__=='__main__':
    main()
