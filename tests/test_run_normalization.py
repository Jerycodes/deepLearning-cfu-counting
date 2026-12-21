"""Alte train_stats-Checkpoints müssen identisch normalisiert ausgewertet werden."""
import json
import pytest
import torch
from torch import nn
from cfu import evaluate


def test_load_run_recovers_training_statistics(tmp_path, monkeypatch):
    folder = tmp_path/'experiments/runs/old_run'
    (folder/'checkpoints').mkdir(parents=True)
    (folder/'config.yaml').write_text(json.dumps({'data':{'normalize':'train_stats'}}))
    values = {'mean':[0.2,0.3,0.4], 'std':[0.1,0.2,0.3]}
    (folder/'summary.json').write_text(json.dumps({'normalize_values':values}))
    torch.save(nn.Linear(1,1).state_dict(), folder/'checkpoints/best.pt')
    monkeypatch.setattr(evaluate, 'repo_root', lambda: tmp_path)
    monkeypatch.setattr(evaluate, 'build_model', lambda cfg: nn.Linear(1,1))
    cfg, _, _, _ = evaluate.load_run('old_run', torch.device('cpu'))
    assert cfg['data']['normalize_values'] == values
    (folder/'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='Trainingsnormalisierung fehlt'):
        evaluate.load_run('old_run', torch.device('cpu'))
