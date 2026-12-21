# In einer Colab-Zelle nach Setup ausführen; benötigt repo, pd und save_results.
EXPLAIN_RUN = 'E08_small_cnn_katharina'
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from cfu.evaluate import load_run
from cfu.data.dataset import build_transforms, IMAGENET_MEAN, IMAGENET_STD
from cfu.explain import overlay
cfg, model, run_dir, device = load_run(EXPLAIN_RUN)
nv = cfg['data'].get('normalize_values') or json.loads((run_dir/'summary.json').read_text()).get('normalize_values') or {}
if cfg['data'].get('normalize') == 'train_stats':
    assert nv.get('mean') and nv.get('std'), 'Trainingsnormalisierung fehlt.'
    cfg['data']['normalize_values'] = nv
mean = nv.get('mean', IMAGENET_MEAN)
std = nv.get('std', IMAGENET_STD)
tf = build_transforms(cfg, train=False, mean=mean, std=std)
preds = pd.read_csv(run_dir/'val_predictions.csv', dtype={'image_id':str})
preds = preds.sort_values(['abs_error','image_id'], ascending=[False,True])
samples = pd.concat([preds.head(3), preds.tail(3)]).drop_duplicates('image_id')
image_dir = Path(os.environ['CFU_PREPARED_ROOT'])/cfg['data']['prepared']/'images'
output = run_dir/'explainability_corrected'
output.mkdir(exist_ok=True)
# Forward-Hook plus autograd.grad vermeidet Konflikte mit Inplace-ReLU und Backward-Hooks.
for _, row in samples.iterrows():
    image = Image.open(image_dir/f"{row['image_id']}.jpg").convert('RGB')
    x = tf(image).unsqueeze(0).to(device).requires_grad_(True)
    activations = []
    handle = model.last_conv_layer().register_forward_hook(lambda module, inputs, out: activations.append(out))
    try:
        model.zero_grad(set_to_none=True)
        prediction = model(x)
        predicted_count = float(torch.expm1(prediction).clamp_min(0).item()) if cfg['data'].get('target') == 'log1p' else float(prediction.item())
        assert abs(predicted_count-float(row['y_pred'])) < 0.05, f"Vorhersage passt nicht: {predicted_count} vs {row['y_pred']}"
        gradients = torch.autograd.grad(prediction.sum(), activations[0])[0]
        weights = gradients.mean(dim=(2,3), keepdim=True)
        heat = torch.relu((weights*activations[0]).sum(1,keepdim=True))
        heat = torch.nn.functional.interpolate(heat, size=x.shape[-2:], mode='bilinear', align_corners=False)[0,0]
        heat = heat.detach().cpu().numpy()
        heat -= heat.min()
        heat /= heat.max()+1e-8
    finally:
        handle.remove()
    fig, axes = plt.subplots(1,2,figsize=(9,4))
    axes[0].imshow(image)
    axes[1].imshow(overlay(x[0].detach().cpu(), heat, mean, std))
    for ax in axes: ax.axis('off')
    fig.suptitle(f"{row['image_id']}: wahr {row['y_true']:.0f}, Vorhersage {row['y_pred']:.1f}")
    fig.tight_layout()
    fig.savefig(output/f"gradcam_{row['image_id']}.png",dpi=150)
    plt.show()
    plt.close(fig)
samples.to_csv(output/'selected_validation_examples.csv',index=False)
save_results(EXPLAIN_RUN+'_bonus_corrected')
