"""Shared bank adapter with concept-disjoint development and full refit."""
from __future__ import annotations
import numpy as np
from . import banks
from .contract import (row_spec, base_protocol, source_subjects, select_channels,
                       frozen_concept_split, validation_panel_indices)
from .io import sha256_file


def split_indices(concepts):
    canonical = np.asarray(list(dict.fromkeys(map(int, concepts))), dtype=np.int64)
    split = frozen_concept_split(canonical)
    fit = np.flatnonzero(np.isin(concepts, split.train))
    panels = validation_panel_indices(concepts, split.validation)
    if fit.shape != (13240,) or any(p.shape != (165,) for p in panels):
        raise ValueError('Noncanonical development split')
    return fit, panels


def training_arrays(paths, method, selector, subject, *, tuning=False):
    row = row_spec(method)
    cohort = (subject,) if base_protocol(selector) == 'within' else source_subjects(subject)
    eeg_banks = {s: banks.load_eeg_training(paths, s) for s in cohort}
    reference = eeg_banks[cohort[0]]
    for bank in eeg_banks.values():
        if (bank.image_ids != reference.image_ids or bank.channel_names != reference.channel_names
                or not np.array_equal(bank.concept_ids, reference.concept_ids)):
            raise ValueError('Across-subject bank alignment differs')
    visual = banks.load_visual_training(paths, row.visual_key)
    if visual.image_ids != reference.image_ids:
        raise ValueError('EEG and visual image order differs')
    fit, panels = split_indices(reference.concept_ids)
    indices = fit if tuning else np.arange(len(reference.image_ids))
    eeg = np.concatenate([select_channels(np.asarray(eeg_banks[s].eeg[indices]), row.channels) for s in cohort])
    target = np.asarray(visual.features[indices])
    visual_indices = None
    if len(cohort) > 1:
        if row.family == 'vieeg':
            visual_indices = np.tile(np.arange(len(indices)), len(cohort))
        else:
            target = np.concatenate([target] * len(cohort))
    subject_ids = np.concatenate([np.full(len(indices), s, dtype=np.int64) for s in cohort])
    return eeg, target, subject_ids, eeg_banks, panels, visual_indices


def official_inputs(paths, method, subject):
    row = row_spec(method)
    eeg = banks.load_eeg_official(paths, subject)
    visual = banks.load_visual_official(paths, row.visual_key)
    if eeg.image_ids != visual.image_ids:
        raise ValueError('Official EEG and gallery identity/order differs')
    return select_channels(np.asarray(eeg.eeg), row.channels), np.asarray(visual.features), eeg.image_ids


def input_identity(paths, method, selector, subject, *, official=False):
    row = row_spec(method)
    cohort = (subject,) if base_protocol(selector) == 'within' else source_subjects(subject)
    selected = []
    for s in cohort:
        selected += [paths.processed / f'sub-{s:02d}' / name for name in
                     ('train_eeg.npy', 'train_items.tsv', 'channels.txt')]
    selected += [paths.visuals / row.visual_key / name for name in ('train.npy', 'train_ids.txt')]
    if official:
        selected += [paths.processed / f'sub-{subject:02d}' / name for name in ('official_eeg.npy', 'official_items.tsv')]
        selected += [paths.visuals / row.visual_key / name for name in ('official.npy', 'official_ids.txt')]
    return {str(p.relative_to(paths.root)): sha256_file(p) for p in selected}
