import json
from pathlib import Path
import numpy as np
import pytest
import torch
from tsgeeg_baselines.contract import ROW_IDS, maximum_epoch
from tsgeeg_baselines.methods.hive import HiveConfig, native_clip_loss
from tsgeeg_baselines.methods.vieeg import ViEEGConfig
from tsgeeg_baselines.runner import selection_key
from tsgeeg_baselines.io import seal, verify_seal
from tsgeeg_baselines.metrics import retrieval_metrics


def test_native_hive_branches_and_training_budget():
    paper = HiveConfig('hive_paper_rn50_b32_vae_g17', 2025)
    release = HiveConfig('hive_release_synclr_b32_vae_g17', 2025)
    assert paper.branch_dims == (1024, 512, 1024)
    assert release.branch_dims == (768, 512, 1024)
    assert paper.batch_size == 1024 and paper.warmup_steps == 10 and release.warmup_steps == 0
    logits = torch.randn(4, 4, requires_grad=True)
    expected = (torch.nn.functional.cross_entropy(logits, torch.arange(4)) +
                torch.nn.functional.cross_entropy(logits.T, torch.arange(4))) / 2
    torch.testing.assert_close(native_clip_loss(logits), expected)


def test_native_vieeg_paper_release_configs():
    paper = ViEEGConfig.for_row('vieeg_paper_birefnet_h14_g63', 'calibrated_loso')
    release = ViEEGConfig.for_row('vieeg_release_birefnet_h14_g63', 'calibrated_loso')
    assert (paper.n_head, paper.learning_rate, paper.max_epochs) == (3, .002, 40)
    assert (release.n_head, release.learning_rate, release.max_epochs) == (1, .0002, 80)
    assert paper.batch_size == release.batch_size == 1000
    assert paper.adam_betas == (.5, .999)


def test_selection_keeps_exact_ties_and_native_domains():
    a = {'epoch': 1, 'loss': 1., 'top1': .9}
    b = {'epoch': 2, 'loss': 1. - 1e-15, 'top1': .1}
    assert selection_key('nb_inter', b) < selection_key('nb_inter', a)
    c = {**a, 'epoch': 3}
    assert selection_key('eegit_leak', a) < selection_key('eegit_leak', c)
    assert maximum_epoch(ROW_IDS[0], 'nb_inter') == 25
    assert maximum_epoch(ROW_IDS[2], 'nb_inter') == 40
    assert maximum_epoch(ROW_IDS[3], 'nb_inter') == 80


def test_published_epochs_cover_only_four_actual_models():
    root = Path(__file__).resolve().parents[2]
    values = json.loads((root / 'baselines/configs/published_epochs.json').read_text())['rows']
    assert len(values) == 80
    assert {x['method'] for x in values} == set(ROW_IDS)
    assert len({(x['method'], x['selector'], x['subject']) for x in values}) == 80
    for row in values:
        assert 1 <= row['selected_epoch'] <= maximum_epoch(row['method'], row['selector'])


def test_score_ties_and_sealed_metadata():
    metrics = retrieval_metrics(np.ones((200, 200), dtype=np.float32)).as_dict()
    assert metrics['top1'] == 0 and metrics['mrr'] == pytest.approx(1/200)
    value = seal({'epoch': 5}); verify_seal(value)
    value['epoch'] = 6
    with pytest.raises(ValueError): verify_seal(value)


def test_source_verification_requires_explicit_checkout(tmp_path):
    from tsgeeg_baselines.io import verify_source
    lock = tmp_path / 'lock.json'
    lock.write_text(json.dumps({'revision': 'a', 'files': {'model.py': 'b'}}))
    with pytest.raises(ValueError, match='explicit'):
        verify_source('', lock)
    with pytest.raises(FileNotFoundError, match='checkout is missing'):
        verify_source(tmp_path / 'missing', lock)
    with pytest.raises(ValueError, match='checkout root'):
        verify_source(tmp_path, lock)


@pytest.mark.parametrize('log_scale', [-float('inf'), float('inf'), -1e9])
def test_neurobridge_rejects_invalid_vieeg_temperature(log_scale):
    from types import SimpleNamespace
    from tsgeeg_baselines.runner import _evaluate
    adapter = SimpleNamespace(logit_scale=torch.tensor(log_scale))
    with pytest.raises(FloatingPointError, match='finite and positive'):
        _evaluate('nb_intra', adapter, 'vieeg_release_birefnet_h14_g63',
                  np.eye(200, dtype=np.float32), None)


def test_hive_snapshot_detaches_and_native_restore_is_exact():
    from tsgeeg_baselines.methods.hive import HiveAdapter
    source = object.__new__(HiveAdapter)
    source.model = torch.nn.Linear(2, 2)
    source.device = torch.device('cpu')
    expected = {k: v.detach().clone() for k, v in source.model.state_dict().items()}
    state = source.export_inference_state()
    with torch.no_grad():
        for p in source.model.parameters(): p.add_(100)
    target = object.__new__(HiveAdapter)
    target.model = torch.nn.Linear(2, 2)
    target.device = torch.device('cpu')
    target.restore_inference_state(state)
    for k, v in target.model.state_dict().items(): torch.testing.assert_close(v, expected[k], rtol=0, atol=0)
    with pytest.raises(ValueError): target.restore_inference_state({**state, 'extra': 1})


def test_vieeg_snapshot_restores_temperature_and_training_seed():
    from tsgeeg_baselines.methods.vieeg import ViEEGAdapter
    source = object.__new__(ViEEGAdapter)
    source.device = torch.device('cpu')
    source._model = torch.nn.Linear(2, 2, bias=False)
    source._logit_scale = torch.nn.Parameter(torch.tensor(2.5))
    source._fit_seed = 2027
    state = source.export_inference_state()
    target = object.__new__(ViEEGAdapter)
    target.device = torch.device('cpu')
    target._model = None; target._logit_scale = None; target._fit_seed = None
    target._new_model = lambda: torch.nn.Linear(2, 2, bias=False)
    target.restore_inference_state(state)
    assert target._fit_seed == 2027 and float(target.logit_scale.detach()) == 2.5
    for k, v in target.model.state_dict().items():
        torch.testing.assert_close(v, state['model_state_dict'][k], rtol=0, atol=0)
