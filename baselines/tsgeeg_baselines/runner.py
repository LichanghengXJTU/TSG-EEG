"""Single-cell native HIVE/ViEEG tuning, refitting, selection and replay.

Scientific budgets stay fixed. A partial reproduction selects fewer subjects
and seeds, not fewer images, candidates, batches or epochs.
"""
from __future__ import annotations
from dataclasses import asdict
import json
import platform
from pathlib import Path
import numpy as np
import torch

from .banks import load_visual_training
from .contract import (Paths, SUBJECTS, FORMAL_SEEDS, row_spec, base_protocol,
                       maximum_epoch, select_channels)
from .controlled import fit_vieeg_controlled
from .inputs import training_arrays, official_inputs, input_identity
from .io import (verify_source, sha256_file, write_json, code_identity, seal, verify_seal)
from .metrics import retrieval_metrics


def make_adapter(method, selector, seed, source_root, device):
    row = row_spec(method)
    if row.family == 'hive':
        from .methods.hive import HiveAdapter, HiveConfig
        return HiveAdapter(HiveConfig(row_id=method, seed=seed), source_root, device)
    from .methods.vieeg import ViEEGAdapter, ViEEGConfig
    return ViEEGAdapter(ViEEGConfig.for_row(method, base_protocol(selector)), source_root, device)


def score(adapter, method, eeg, visual, subject):
    values = adapter.score(eeg, visual, np.full(len(eeg), subject, dtype=np.int64)) if row_spec(method).family == 'hive' else adapter.score(eeg, visual)
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (len(eeg), len(visual)) or not np.isfinite(values).all():
        raise ValueError('Invalid score matrix')
    return values


def selection_key(selector, observation):
    if selector in {'nb_intra', 'nb_inter'}:
        return (observation['loss'], -observation['top1'], observation['epoch'])
    if selector == 'eegit_leak':
        return (-observation['top1'], observation['epoch'])
    raise ValueError('This selector does not select from official observations')


def _destination(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a fresh output directory; existing runs are immutable')
    output.mkdir(parents=True, exist_ok=True)
    return output


def _identity(method, selector, subject, seed):
    row_spec(method)
    base_protocol(selector)
    if subject not in SUBJECTS or seed not in (*FORMAL_SEEDS, 2024):
        raise ValueError('Subject/seed outside the published protocol')
    return {'method': method, 'selector': selector, 'subject': subject, 'seed': seed}


def tune(*, data_root, source_root, source_lock, output, method, selector, subject, device='cuda:0'):
    if selector not in {'strict_within', 'strict_loso'}:
        raise ValueError('Development tuning is only defined for Strict selectors')
    identity = _identity(method, selector, subject, 2024)
    source = verify_source(source_root, source_lock)
    paths = Paths.resolve(data_root)
    inputs = input_identity(paths, method, selector, subject)
    eeg, target, subjects, eeg_banks, panels, visual_indices = training_arrays(paths, method, selector, subject, tuning=True)
    visual = load_visual_training(paths, row_spec(method).visual_key)
    adapter = make_adapter(method, selector, 2024, source_root, device)
    output = _destination(output)
    history = []
    if row_spec(method).family == 'hive':
        def observe(current, stats):
            values = [current.validate(select_channels(np.asarray(bank.eeg[p]), 17),
                      np.asarray(visual.features[p]), np.full(len(p), s, dtype=np.int64)).top1
                      for s, bank in eeg_banks.items() for p in panels]
            history.append({'epoch': stats.epoch, 'train_loss': stats.mean_loss,
                            'selection_value': float(np.mean(values, dtype=np.float64))})
            write_json(output / 'history.json', history)
        adapter.fit(eeg, target, subjects, 25, on_epoch_end=observe)
        chosen = min(history, key=lambda x: (-x['selection_value'], x['epoch']))
        rule = 'maximum development Top-1; earlier epoch on exact ties'
    else:
        from .methods.vieeg import ViEEGEvalSet
        validation = [ViEEGEvalSet(eeg=np.asarray(bank.eeg[p]), visual=visual.features,
                      visual_indices=p, name=f'sub-{s:02d}_panel-{j:02d}')
                      for s, bank in eeg_banks.items() for j, p in enumerate(panels)]
        fit = adapter.fit(eeg, target, seed=2024, visual_indices=visual_indices, validation_sets=validation)
        history = [{'epoch': x.epoch, 'train_loss': x.train_loss, 'selection_value': x.validation_loss}
                   for x in fit.history]
        chosen = min(history, key=lambda x: (x['selection_value'], x['epoch']))
        rule = 'minimum development native validation loss; earlier epoch on exact ties'
    result = seal({'schema': 'tsgeeg-baseline-selection-v1', **identity, 'scope': 'development',
                   'selected_epoch': chosen['epoch'], 'selection_value': chosen['selection_value'],
                   'rule': rule, 'source': source, 'inputs': inputs, 'history': history,
                   'code': code_identity(), 'runtime': {'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__}})
    write_json(output / 'history.json', history)
    write_json(output / 'selection.json', result)
    return result


def _protocol_evaluator(selector, protocol_root, work):
    if selector.startswith('nb_'):
        if protocol_root is None: raise ValueError('NB requires the locked NeuroBridge source checkout')
        from .neurobridge_hooks import NeuroBridgeEvaluator
        return NeuroBridgeEvaluator(Path(protocol_root))
    if selector.startswith('eegit_'):
        if protocol_root is None: raise ValueError('EEGiT requires the locked EEGiT source checkout')
        from .eegit_hooks import EEGiTHookRunner
        return EEGiTHookRunner(Path(protocol_root), work)
    return None


def _evaluate(selector, adapter, method, scores, evaluator, *, epoch=0, final=False):
    metrics = retrieval_metrics(scores).as_dict()
    logits = scores
    if selector.startswith('nb_'):
        if row_spec(method).family == 'vieeg':
            scale = adapter.logit_scale.detach().cpu().float().exp()
            if scale.numel() != 1 or not torch.isfinite(scale).all() or not bool(scale > 0):
                raise FloatingPointError('ViEEG learned temperature scale must be finite and positive')
            logits = (torch.from_numpy(scores.copy()) * scale).numpy()
        result = evaluator.evaluate(logits, ranking_scores=scores)
        metrics.update(result.as_dict())
    elif selector.startswith('eegit_'):
        result = evaluator.test(scores) if final else evaluator.validation(scores, epoch=epoch)
        metrics.update(result.as_dict())
    return metrics, np.asarray(logits, dtype=np.float32)


def train(*, data_root, source_root, source_lock, output, method, selector, subject,
          seed=2025, device='cuda:0', selection=None, recipe=None, protocol_root=None):
    if seed not in FORMAL_SEEDS:
        raise ValueError('Refits use seeds 2025–2029')
    identity = _identity(method, selector, subject, seed)
    source = verify_source(source_root, source_lock)
    paths = Paths.resolve(data_root)
    inputs = input_identity(paths, method, selector, subject)
    horizon = maximum_epoch(method, selector)
    choice = None
    if selector.startswith('strict_'):
        if bool(selection) == bool(recipe):
            raise ValueError('Strict refit requires exactly one development selection or published recipe')
        if recipe:
            published = json.loads(Path(recipe).read_text())
            if published.get('schema') != 'tsgeeg-published-baseline-epochs-v1':
                raise ValueError('Invalid published baseline recipe')
            matches = [r for r in published['rows'] if (r['method'], r['selector'], r['subject']) == (method, selector, subject)]
            if len(matches) != 1: raise ValueError('Missing/duplicate published epoch')
            choice = {**matches[0], 'content_sha256': sha256_file(recipe), 'origin': 'published'}
        else:
            choice = json.loads(Path(selection).read_text()); verify_seal(choice)
            if (choice.get('schema') != 'tsgeeg-baseline-selection-v1' or choice.get('scope') != 'development'
                or choice.get('seed') != 2024 or choice.get('method') != method or choice.get('selector') != selector
                or choice.get('subject') != subject or choice.get('source') != source or choice.get('inputs') != inputs
                or choice.get('code') != code_identity()):
                raise ValueError('Strict selection is not bound to these inputs/source/method/target/code')
        horizon = choice['selected_epoch']
        if type(horizon) is not int or not 1 <= horizon <= maximum_epoch(method, selector):
            raise ValueError('Invalid selected epoch')
    eeg, target, subjects, _, _, visual_indices = training_arrays(paths, method, selector, subject)
    output = _destination(output)
    evaluator = _protocol_evaluator(selector, protocol_root, output / 'hook_logs')
    adapter = make_adapter(method, selector, seed, source_root, device)
    official = official_inputs(paths, method, subject) if selector in {'nb_intra', 'nb_inter', 'eegit_leak'} else None
    stopper = None
    if selector == 'eegit_intra':
        from .early_stop import EEGiTTrainLossStopper
        stopper = EEGiTTrainLossStopper()
    history, best, best_state = [], None, None
    def observe(current, stats):
        nonlocal best, best_state
        train_loss = float(stats.mean_loss if hasattr(stats, 'mean_loss') else stats.train_loss)
        observation = {'epoch': int(stats.epoch), 'train_loss': train_loss}
        stop = False
        if official is not None:
            scores = score(current, method, *official[:2], subject)
            metrics, logits = _evaluate(selector, current, method, scores, evaluator, epoch=stats.epoch)
            observation.update(metrics)
            directory = output / 'epochs'; directory.mkdir(exist_ok=True)
            np.save(directory / f'{stats.epoch:03d}_scores.npy', scores, allow_pickle=False)
            if selector.startswith('nb_'):
                np.save(directory / f'{stats.epoch:03d}_logits.npy', logits, allow_pickle=False)
            if best is None or selection_key(selector, observation) < selection_key(selector, best):
                best, best_state = dict(observation), current.export_inference_state()
        elif stopper is not None:
            stopped = stopper.update(train_loss)
            observation['early_stopping'] = asdict(stopped)
            stop = stopped.should_stop
        history.append(observation)
        write_json(output / 'history.json', history)
        return stop
    if row_spec(method).family == 'hive':
        fit = adapter.fit(eeg, target, subjects, horizon, on_epoch_end=observe)
    else:
        fit = fit_vieeg_controlled(adapter, eeg, target, seed=seed, epochs=horizon,
                                  visual_indices=visual_indices, on_epoch_end=observe)
    if official is not None:
        if best is None or len(history) != horizon:
            raise RuntimeError('Selection requires the complete native epoch domain')
        adapter.restore_inference_state(best_state)
        selected_epoch = best['epoch']
    else:
        selected_epoch = history[-1]['epoch']
    payload = {'schema': 'tsgeeg-baseline-inference-v1', **identity, 'selected_epoch': selected_epoch,
               'source': source, 'inputs': inputs, 'code': code_identity(),
               'runtime': {'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__},
               'selection_sha256': choice['content_sha256'] if choice else None,
               'selection_origin': choice.get('origin', 'development') if choice else 'official' if official else 'train_loss',
               'selection_inputs': input_identity(paths, method, selector, subject, official=True) if official else None,
               'nonblind': selector in {'nb_intra', 'nb_inter', 'eegit_leak'},
               'state': adapter.export_inference_state()}
    checkpoint = output / 'checkpoint.pt'
    torch.save(payload, checkpoint)
    write_json(output / 'checkpoint.json', seal({k: v for k, v in payload.items() if k != 'state'} | {'checkpoint_sha256': sha256_file(checkpoint)}))
    # Restore the actual saved inference artifact before final scoring.
    result = evaluate(data_root=data_root, source_root=source_root, source_lock=source_lock,
                      checkpoint=checkpoint, output=output / 'evaluation', device=device,
                      protocol_root=protocol_root)
    write_json(output / 'run.json', seal({**identity, 'selected_epoch': selected_epoch,
        'completed_epochs': len(history), 'fit': asdict(fit), 'nonblind': payload['nonblind'],
        'checkpoint_sha256': sha256_file(checkpoint), 'evaluation': result}))
    return result


def evaluate(*, data_root, source_root, source_lock, checkpoint, output, device='cuda:0', protocol_root=None):
    checkpoint = Path(checkpoint)
    manifest = json.loads(checkpoint.with_suffix('.json').read_text()); verify_seal(manifest)
    if manifest['checkpoint_sha256'] != sha256_file(checkpoint):
        raise ValueError('Checkpoint bytes changed')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if {k: v for k, v in payload.items() if k != 'state'} != {k: v for k, v in manifest.items() if k not in {'checkpoint_sha256','content_sha256'}}:
        raise ValueError('Checkpoint metadata differs from its manifest')
    method, selector, subject, seed = (payload[k] for k in ('method', 'selector', 'subject', 'seed'))
    _identity(method, selector, subject, seed)
    source = verify_source(source_root, source_lock)
    paths = Paths.resolve(data_root)
    if source != payload['source'] or input_identity(paths, method, selector, subject) != payload['inputs'] or payload['code'] != code_identity():
        raise ValueError('Inference inputs/source/code differ from training')
    if payload.get('selection_inputs') is not None and input_identity(paths, method, selector, subject, official=True) != payload['selection_inputs']:
        raise ValueError('Official selection data differ from evaluation data')
    output = _destination(output)
    adapter = make_adapter(method, selector, seed, source_root, device)
    adapter.restore_inference_state(payload['state'])
    official = official_inputs(paths, method, subject)
    scores = score(adapter, method, *official[:2], subject)
    if scores.shape != (200, 200): raise ValueError('Official evaluation must remain 200-way')
    evaluator = _protocol_evaluator(selector, protocol_root, output / 'hook_logs')
    metrics, logits = _evaluate(selector, adapter, method, scores, evaluator, final=True)
    np.save(output / 'scores.npy', scores, allow_pickle=False)
    if selector.startswith('nb_'): np.save(output / 'selected_logits.npy', logits, allow_pickle=False)
    result = seal({'schema': 'tsgeeg-baseline-evaluation-v1', **_identity(method, selector, subject, seed),
        'selected_epoch': payload['selected_epoch'], 'metrics': metrics, 'nonblind': payload['nonblind'],
        'scores_sha256': sha256_file(output / 'scores.npy'), 'checkpoint_sha256': sha256_file(checkpoint),
        'inputs': input_identity(paths, method, selector, subject, official=True), 'image_ids': list(official[2])})
    write_json(output / 'metrics.json', result)
    return result
