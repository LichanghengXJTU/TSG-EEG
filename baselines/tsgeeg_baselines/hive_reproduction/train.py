"""Official BrainCLIPModel + Trainer with pinned data and non-pickle resume IO."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import sys
import time
from functools import partial

from .prepare import validate_prepared

import numpy as np
import torch
from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed

from .common import BRANCHES, sha, state_sha, atomic_json, save_tree, load_tree

class AuthorDataset(torch.utils.data.Dataset):
    def __init__(self, directory):
        root = Path(directory)
        receipt = json.loads((root / 'data_receipt.json').read_text())['splits']['train']
        assert sha(root / 'train_eeg.npy') == receipt['eeg_sha256']
        self.eeg = np.load(root / 'train_eeg.npy', allow_pickle=False)
        assert sha(root / 'train_ids.json') == receipt['ids_sha256']
        self.ids = json.loads((root / 'train_ids.json').read_text())
        self.emb = {}
        for key in BRANCHES:
            path = root / f'train_{key}.npy'; assert sha(path) == receipt['branches'][key]['sha256']
            self.emb[key] = np.load(path, allow_pickle=False)
        assert self.eeg.shape == (16540, 17, 250) and len(set(self.ids)) == 16540
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        return {'eeg': self.eeg[i], 'embs': {k: v[i] for k, v in self.emb.items()}, 'image_id': self.ids[i]}

def collate(batch, subject):
    # Numerically identical to upstream's torch.tensor(list, dtype=float32).
    return {'brain_signals': torch.from_numpy(np.stack([v['eeg'] for v in batch])),
            'embs': {k: torch.from_numpy(np.stack([v['embs'][k] for v in batch])) for k in BRANCHES},
            'subject_ids': torch.full((len(batch),), subject, dtype=torch.long),
            'image_ids': [v['image_id'] for v in batch], 'return_loss': True}

class SafeStateTrainer(Trainer):
    """The optimizer/scheduler/training algorithm remains upstream Trainer.

    The installed Transformers refuses pickle optimizer loading on torch<2.6.
    Save tensor states in safetensors and containers/RNG metadata in JSON, so
    resuming never disables that check or executes pickle deserialization.
    """
    def _save_optimizer_and_scheduler(self, output_dir):
        assert self.args.world_size == 1
        save_tree(Path(output_dir) / 'safe_training_state',
                  {'optimizer': self.optimizer.state_dict(), 'scheduler': self.lr_scheduler.state_dict()})
    def _load_optimizer_and_scheduler(self, checkpoint):
        if checkpoint is None: return
        state = load_tree(Path(checkpoint) / 'safe_training_state')
        self.optimizer.load_state_dict(state['optimizer']); self.lr_scheduler.load_state_dict(state['scheduler'])
    def _save_rng_state(self, output_dir):
        save_tree(Path(output_dir) / 'safe_rng_state', {'python': random.getstate(), 'numpy': np.random.get_state(),
                  'cpu': torch.random.get_rng_state(), 'cuda': torch.cuda.random.get_rng_state_all()})
    def _load_rng_state(self, checkpoint):
        if checkpoint is None: return
        state = load_tree(Path(checkpoint) / 'safe_rng_state')
        random.setstate(state['python']); np.random.set_state(state['numpy'])
        torch.random.set_rng_state(state['cpu']); torch.cuda.random.set_rng_state_all(state['cuda'])

class Progress(TrainerCallback):
    def __init__(self, root, stop_after): self.root, self.stop_after = Path(root), stop_after
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        assert model.training and model.vision_model.training
        assert model.vision_model.block.layers[0].ff.dropout.p == 0.1
        assert all(not p.requires_grad for p in model.vision_model.parameters())
        return control
    def on_step_end(self, args, state, control, **kwargs):
        atomic_json(self.root / 'progress.json', {'step': state.global_step, 'epoch': state.epoch,
                    'target_steps': 425, 'time': time.time(), 'preflight': self.stop_after is not None})
        if self.stop_after is not None and state.global_step >= self.stop_after:
            control.should_save = True; control.should_training_stop = True
        return control

def main(argv=None):
    p = argparse.ArgumentParser(); p.add_argument('--source-dir', required=True); p.add_argument('--data', required=True)
    p.add_argument('--prior', required=True); p.add_argument('--output', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--subject', type=int, required=True)
    p.add_argument('--input-manifest', required=True)
    p.add_argument('--stop-after', type=int); p.add_argument('--resume'); a = p.parse_args(argv)
    receipt = validate_prepared(a.data, a.input_manifest, a.subject)
    if not 1 <= a.subject <= 10 or a.seed not in range(2025, 2030):
        raise ValueError('Invalid subject or formal seed')
    root = Path(a.output); root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.train.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    subject_binding = {'subject': a.subject, 'seed': a.seed,
        'prepared_data_receipt_sha256': sha(Path(a.data) / 'data_receipt.json'),
        'input_manifest_sha256': sha(a.input_manifest), 'training_source_sha256': sha(__file__)}
    subject_binding_path = root / 'subject_binding.json'
    if subject_binding_path.exists():
        if json.loads(subject_binding_path.read_text()) != subject_binding:
            raise ValueError('Refusing to resume training with different subject/data/code')
    else:
        if any(p.name != '.train.lock' for p in root.iterdir()):
            raise ValueError('Training output already contains files without a subject binding')
        atomic_json(subject_binding_path, subject_binding)
    if (root / 'completed.json').exists(): raise FileExistsError('Completed run is immutable')
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expose exactly one GPU'
    sys.path.insert(0, str(Path(a.source_dir).resolve()))
    from main.models_clip import BrainCLIPModel, CLIPConfig
    from main.models_adapter import FusionEncoderModel
    cfg = FusionEncoderModel.load_config(a.prior, subfolder='fusion_encoder')
    assert cfg['hidden_size'] == 1024 and cfg['intermediate_size'] == 4096 and cfg['proj_meta'] == BRANCHES
    set_seed(a.seed)  # Explicitly before model construction; upstream also resets after loading.
    model = BrainCLIPModel(CLIPConfig(hidden_size=1024, intermediate_size=4096, dropout=0.1,
                            brain_backbone='brain_mlp', brain_channels=17, brain_sequence_length=250,
                            logit_scale_init_value=2.6592, proj_meta=cfg['proj_meta']))
    prior = FusionEncoderModel.from_pretrained(a.prior, subfolder='fusion_encoder', local_files_only=True)
    model.vision_model.load_state_dict(prior.vision_model.state_dict(), strict=True); del prior
    model.vision_model.requires_grad_(False)
    initial_sha = state_sha(model.state_dict()); frozen_sha = state_sha(model.vision_model.state_dict())
    set_seed(a.seed)
    dataset = AuthorDataset(a.data)
    args = TrainingArguments(output_dir=str(root), seed=a.seed, data_seed=a.seed,
        per_device_train_batch_size=1024, gradient_accumulation_steps=1, dataloader_drop_last=False,
        num_train_epochs=25, max_steps=-1, optim='adamw_torch', learning_rate=5e-4, weight_decay=.05,
        adam_beta1=.9, adam_beta2=.995, adam_epsilon=1e-8, max_grad_norm=1., lr_scheduler_type='cosine', warmup_steps=10,
        bf16=True, fp16=False, tf32=False, dataloader_num_workers=8, dataloader_pin_memory=False,
        do_train=True, do_eval=False, do_predict=False, eval_strategy='no', load_best_model_at_end=False,
        save_strategy='epoch', save_total_limit=1, save_safetensors=True, remove_unused_columns=False,
        label_names=[], report_to=[], logging_strategy='steps', logging_steps=50, disable_tqdm=True)
    assert not args.do_eval and str(args.eval_strategy) == 'IntervalStrategy.NO' and args.world_size == 1
    trainer = SafeStateTrainer(model=model, args=args, train_dataset=dataset, data_collator=partial(collate, subject=a.subject),
                               callbacks=[Progress(root, a.stop_after)])
    trainer.create_optimizer()
    names = {id(v): k for k, v in model.named_parameters()}
    groups = [{'weight_decay': g['weight_decay'], 'parameters': [names[id(v)] for v in g['params']]}
              for g in trainer.optimizer.param_groups]
    assert [len(g['parameters']) for g in groups] == [4, 3], groups
    assert 'logit_scale' in groups[0]['parameters'] and groups[0]['weight_decay'] == .05
    assert len(trainer.get_train_dataloader()) == 17
    atomic_json(root / 'config_receipt.json', {'subject': a.subject, 'seed': a.seed, 'initial_state_sha256': initial_sha,
        'frozen_vision_sha256': frozen_sha, 'optimizer_groups': groups, 'training_arguments': args.to_dict(),
        'model_config': model.config.to_dict(), 'prepared_data_receipt_sha256': sha(Path(a.data)/'data_receipt.json'),
        'source_sha256': sha(__file__), 'resume_format': 'safetensors+typed JSON; no pickle loading',
        'data_loader': 'prepared author tensors; upstream mean dtype and original order retained'})
    start = time.monotonic(); result = trainer.train(resume_from_checkpoint=a.resume)
    assert state_sha(model.vision_model.state_dict()) == frozen_sha
    target = a.stop_after or 425; assert trainer.state.global_step == target
    trainer.save_model(str(root / 'final')); trainer.save_state()
    save_tree(root / 'terminal_training_state', {'optimizer': trainer.optimizer.state_dict(),
              'scheduler': trainer.lr_scheduler.state_dict()})
    trainer._save_rng_state(str(root))
    atomic_json(root / ('preflight_completed.json' if a.stop_after else 'completed.json'),
        {'subject': a.subject, 'seed': a.seed, 'global_step': trainer.state.global_step, 'epoch': trainer.state.epoch,
         'model_sha256': state_sha(model.state_dict()), 'initial_state_sha256': initial_sha,
         'frozen_vision_unchanged': True, 'frozen_vision_sha256': frozen_sha,
         'elapsed_seconds': time.monotonic()-start, 'train_metrics': result.metrics})

if __name__ == '__main__': main()
