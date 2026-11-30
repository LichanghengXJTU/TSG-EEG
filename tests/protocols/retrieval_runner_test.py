import copy
import json
from pathlib import Path

import pytest

from tsgeeg.retrieval.campaign import validate_campaign, validate_selection_lock
from tsgeeg.retrieval.io import atomic_json
from tsgeeg.retrieval.protocols import SELECTORS
from tsgeeg.retrieval import runner

_ROOT = Path(__file__).parents[2]
_SELECTION = _ROOT / 'configs/selected/retrieval_5x5.json'


def configuration(**changes):
    return {'phase': 'formal', 'grid_size': 5, 'selection_lock': str(_SELECTION),
            'subjects': [8], 'seeds': [2025], 'selectors': ['strict_within'], **changes}


def test_disclosed_selections_are_complete_and_all_grids_transfer_exact_values():
    selection = json.loads(_SELECTION.read_text())
    validate_selection_lock(selection)
    assert len(selection['selections']) == 60
    assert len(selection['strict_winners']) == len(selection['eegit_winners']) == 10
    for n in (3, 4, 5, 6, 10):
        transferred = runner.transfer_selection(selection, n)
        assert transferred['selections'] == selection['selections']
        assert transferred['strict_winners'] == selection['strict_winners']
        assert transferred['eegit_winners'] == selection['eegit_winners']
        validate_selection_lock(transferred)
        if n != 5:
            assert transferred['selection_transfer']['per_grid_hpo'] is False


def test_partial_formal_plan_keeps_scientific_budgets_and_true_oof():
    plan = runner.build_plan(configuration(selectors=['strict_within', 'strict_loso'], grid_size=3))
    validate_campaign(plan)
    assert plan['cell_count'] == 2
    assert plan['data_contract']['training_gallery_size'] == 200
    assert plan['data_contract']['official_gallery_size'] == 200
    tasks = runner.ordered_tasks(plan)
    seen = set()
    for task in tasks:
        assert set(task['dependencies']) <= seen
        if task['kind'].startswith('train_'):
            assert task['epochs'] == {'A':25, 'B':10, 'C':15}[task['stage']]
        if task['kind'] == 'train_C':
            assert len(task['teacher_pairs']) == 9
            assert 8 not in task['source_subjects']
        seen.add(task['task_id'])
    assert set(plan['subset']['subjects']) == {8}
    assert len(tasks) > 3  # LOSO retains full OOF teacher dependencies.


def test_cell_ablations_cannot_start_new_hpo():
    with pytest.raises(ValueError, match='no per-grid HPO'):
        runner.build_plan(configuration(phase='development', grid_size=3))
    with pytest.raises(ValueError, match='seeds'):
        runner.build_plan(configuration(seeds=[2024]))
    with pytest.raises(ValueError, match='selectors'):
        runner.build_plan(configuration(selectors=['made-up']))


def test_local_runner_stops_only_after_a_complete_task(tmp_path):
    config = configuration(run_root=str(tmp_path/'run'), benchmark_root=str(tmp_path/'banks'),
                           visual_root=str(tmp_path/'visual'), device='cpu')
    Path(config['benchmark_root']).mkdir(); Path(config['visual_root']).mkdir()
    plan = runner.build_plan(config)
    called=[]
    def execute(task, **kwargs):
        assert task['kind'] == 'train_A'
        called.append(task['task_id'])
        out = runner.artifact_dir(kwargs['run_root'], task['task_id'])
        atomic_json(out/'receipt.json', {'state':'complete'})
        return {'state':'complete'}
    state=runner.run(plan,config,max_tasks=1,task_executor=execute)
    assert state['state'] == 'stopped_at_task_boundary'
    assert len(called)==1
    assert json.loads((Path(config['run_root'])/'manifest.json').read_text()) == plan


def test_evaluate_requires_completed_training_and_missing_inputs_fail(tmp_path):
    config=configuration(run_root=str(tmp_path/'run'),benchmark_root=str(tmp_path/'banks'),
                         visual_root=str(tmp_path/'visual'),device='cpu')
    plan=runner.build_plan(config)
    with pytest.raises(FileNotFoundError,match='benchmark_root'):
        runner.run(plan,config)
    Path(config['benchmark_root']).mkdir(); Path(config['visual_root']).mkdir()
    with pytest.raises(FileNotFoundError,match='trained dependency'):
        runner.run(plan,config,mode='evaluate')


def test_executor_verifies_completed_task_inputs_and_all_checkpoints(tmp_path, monkeypatch):
    from tsgeeg.retrieval.campaign import seal
    from tsgeeg.retrieval.synthetic import SyntheticBanks, task
    from tsgeeg.retrieval import trainer
    import torch
    torch.set_num_threads(1)
    monkeypatch.setattr(runner, 'code_hash', lambda: 'synthetic-release')
    monkeypatch.setattr(trainer, 'code_hash', lambda: 'synthetic-release')
    banks=SyntheticBanks()
    monkeypatch.setattr(runner, 'CanonicalBanks', lambda *a, **k: banks)
    spec=task('A')
    spec.update(kind='train_A',epochs=2)
    spec=seal(spec)
    kwargs=dict(run_root=tmp_path,benchmark_root=tmp_path,visual_root=tmp_path,device='cpu')
    first=runner.execute(spec,**kwargs)
    assert first['state']=='complete'
    assert runner.execute(spec,**kwargs)==first
    banks.dataset='changed-input'
    with pytest.raises(ValueError,match='different code, inputs'):
        runner.execute(spec,**kwargs)
    banks.dataset='fixture'
    index=runner.artifact_dir(tmp_path,spec['task_id'])/'epoch_index.json'
    value=json.loads(index.read_text());value.pop('A01.pt');atomic_json(index,value)
    with pytest.raises(ValueError,match='complete epoch budget'):
        runner.execute(spec,**kwargs)
