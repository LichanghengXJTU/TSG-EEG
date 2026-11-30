"""Workflow tests use a tiny fake model, never an alternate scientific recipe."""
from dataclasses import dataclass
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from tsgeeg_baselines import runner
from tsgeeg_baselines.io import seal, write_json

METHOD = 'hive_release_synclr_b32_vae_g17'

@dataclass
class Fit:
    epochs: int

class Model:
    def __init__(self): self.epoch = 0
    def fit(self, eeg, target, subject_ids, epochs, on_epoch_end):
        for epoch in range(1, epochs + 1):
            self.epoch = epoch
            on_epoch_end(self, SimpleNamespace(epoch=epoch, mean_loss=1. / epoch))
        return Fit(epochs)
    def export_inference_state(self): return {'epoch': torch.tensor(self.epoch)}
    def restore_inference_state(self, state): self.epoch = int(state['epoch'])
    def score(self, eeg, visual, subject_ids): return np.eye(200, dtype=np.float32) * self.epoch

@pytest.fixture
def controlled(monkeypatch):
    monkeypatch.setattr(runner, 'verify_source', lambda *_: {'revision': 'locked'})
    monkeypatch.setattr(runner, 'code_identity', lambda: {'runner': 'locked'})
    monkeypatch.setattr(runner, 'input_identity', lambda *_, official=False: {'data': 'official' if official else 'train'})
    monkeypatch.setattr(runner, 'training_arrays', lambda *_: (None, None, None, None, None, None))
    monkeypatch.setattr(runner, 'official_inputs', lambda *_: (np.zeros((200, 1)), np.zeros((200, 1)), tuple(map(str, range(200)))))
    monkeypatch.setattr(runner, 'make_adapter', lambda *_: Model())


def test_published_refit_restores_saved_state_before_200way_evaluation(tmp_path, controlled):
    recipe = tmp_path / 'recipe.json'
    write_json(recipe, {'schema': 'tsgeeg-published-baseline-epochs-v1', 'rows': [
        {'method': METHOD, 'selector': 'strict_within', 'subject': 8, 'selected_epoch': 17}]})
    output = tmp_path / 'run'
    result = runner.train(data_root=tmp_path, source_root=tmp_path, source_lock=tmp_path,
                          output=output, method=METHOD, selector='strict_within', subject=8, recipe=recipe)
    assert result['selected_epoch'] == 17
    assert result['metrics']['top1'] == 1.
    assert len(json.loads((output / 'history.json').read_text())) == 17
    manifest = json.loads((output / 'checkpoint.json').read_text())
    assert manifest['selection_origin'] == 'published' and not manifest['nonblind']
    with (output / 'checkpoint.pt').open('ab') as stream: stream.write(b'mutation')
    with pytest.raises(ValueError, match='bytes'):
        runner.evaluate(data_root=tmp_path, source_root=tmp_path, source_lock=tmp_path,
                        checkpoint=output / 'checkpoint.pt', output=tmp_path / 'bad')


def test_strict_rejects_official_selection_before_training(tmp_path, controlled):
    selection = tmp_path / 'selection.json'
    write_json(selection, seal({'scope': 'official', 'selected_epoch': 4}))
    with pytest.raises(ValueError, match='Strict selection'):
        runner.train(data_root=tmp_path, source_root=tmp_path, source_lock=tmp_path,
                     output=tmp_path / 'out', method=METHOD, selector='strict_within', subject=8, selection=selection)


def test_nb_evaluates_every_native_epoch_and_restores_minimum_loss(tmp_path, controlled, monkeypatch):
    class Evaluator:
        def evaluate(self, logits, ranking_scores):
            epoch = int(logits[0, 0])
            return SimpleNamespace(as_dict=lambda: {'loss': float(abs(epoch-7)), 'top1': 1., 'top5': 1.})
    monkeypatch.setattr(runner, '_protocol_evaluator', lambda *_: Evaluator())
    output = tmp_path / 'nb'
    result = runner.train(data_root=tmp_path, source_root=tmp_path, source_lock=tmp_path,
                          output=output, method=METHOD, selector='nb_intra', subject=8)
    assert result['selected_epoch'] == 7 and result['nonblind']
    assert len(json.loads((output / 'history.json').read_text())) == 25
    assert len(list((output / 'epochs').glob('*_logits.npy'))) == 25
    assert np.load(output / 'evaluation/scores.npy')[0, 0] == 7
