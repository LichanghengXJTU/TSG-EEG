"""Align the authors' three native parquet branches to canonical image IDs."""
from pathlib import Path
import numpy as np
import torch
from .banks import read_rows
from .contract import Paths, N_TRAIN_IMAGES, N_OFFICIAL_IMAGES

BRANCHES = (('synclr_vit_b_16', 768), ('CLIP-ViT-B-32-laion2B-s34B-b79K', 512), ('vae', 1024))


def normalize_image_id(value):
    if isinstance(value, bytes): value = value.decode('utf-8')
    return Path(str(value).replace('\\', '/')).stem


def prepare(paths, parquet_root):
    import pyarrow.parquet as pq
    references = sorted(paths.processed.glob('sub-*/train_items.tsv'))
    if not references: raise FileNotFoundError('Prepare at least one EEG subject')
    for split, partition, count, filename in (('train', 'train', N_TRAIN_IMAGES, 'hive_refit_native.pt'),
                                             ('test', 'official', N_OFFICIAL_IMAGES, 'hive_official_native.pt')):
        ids = tuple(x['image_id'] for x in read_rows(references[0].parent / f'{partition}_items.tsv'))
        if len(ids) != count or len(set(ids)) != count: raise ValueError('Noncanonical reference IDs')
        branches = []
        for token, width in BRANCHES:
            shards = sorted(Path(parquet_root).glob(f'things_{split}_{token}-*.parquet'))
            if len(shards) != 2: raise ValueError(f'Expected two {split}/{token} parquet shards')
            rows = [row for shard in shards for row in pq.read_table(shard, columns=['image_id', 'emb']).to_pylist()]
            source_ids = tuple(normalize_image_id(x['image_id']) for x in rows)
            if len(set(source_ids)) != count or set(source_ids) != set(ids): raise ValueError('Parquet image coverage differs')
            array = np.asarray([x['emb'] for x in rows], dtype=np.float32)
            if array.shape != (count, width) or not np.isfinite(array).all(): raise ValueError('Invalid visual branch')
            positions = {value: i for i, value in enumerate(source_ids)}
            branches.append(array[[positions[value] for value in ids]])
        output = paths.assets / 'reuse/hive' / filename
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists(): raise FileExistsError(output)
        torch.save({'features': torch.from_numpy(np.concatenate(branches, axis=1)), 'image_ids': list(ids),
                    'source': 'fakekungfu/Brain-HIVE_Visual_Embeddings', 'branch_dims': [768, 512, 1024]}, output)
