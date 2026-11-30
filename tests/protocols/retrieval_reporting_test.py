import copy
import json
from pathlib import Path
import numpy as np
import pytest
from tsgeeg.retrieval import reporting, runner
from tsgeeg.retrieval.campaign import build_formal_campaign

_ROOT=Path(__file__).parents[2]


def observations(manifest):
    records=[]
    for task in manifest['tasks']:
        if task['kind']!='evaluate': continue
        for epoch in task['checkpoint_epochs']:
            records.append({'evaluation_task_id':task['task_id'],'epoch':epoch,
                'selection_scope':'official','seed':task['seed'],
                'evaluation_subject':task['evaluation_subject'],'stage':task['stage'],
                'checkpoint_sha256':f'{epoch:064x}','scores_sha256':f'{epoch+100:064x}',
                'metrics':{'top1':.2 if epoch!=6 else .3,'top5':.5,'top10':.6,'mrr':.4,'nb_loss':abs(epoch-2)}})
    return records


def test_full_and_partial_reports_do_not_confuse_coverage():
    selection=json.loads((_ROOT/'configs/selected/retrieval_5x5.json').read_text())
    full=build_formal_campaign(selection)
    records=observations(full)
    selected=reporting.select_formal_receipts(full,records)
    assert len(reporting.audit_receipts(full,selected))==300
    summary=reporting.summarize_selected_formal(full,selected,repetitions=20)
    assert summary['cell_count']==300
    assert len(summary['main_results'])==24
    partial=runner.subset_formal(full,[8],['strict_within','nb_intra'])
    subset=observations(partial)
    with pytest.raises(ValueError,match='300-cell'):
        reporting.select_formal_receipts(partial,subset)
    selected=reporting.select_formal_receipts(partial,subset,allow_partial=True)
    assert len(selected)==10
    assert all(r['selected_epoch']==(10 if r['selector']=='strict_within' else 2) for r in selected)
    with pytest.raises(ValueError,match='Incomplete checkpoint'):
        reporting.select_formal_receipts(partial,[r for r in subset if r['epoch']!=1],allow_partial=True)


def test_crossed_pairing_uses_the_same_subject_seed_indices():
    matrix=np.arange(50).reshape(10,5)/100
    result=reporting.paired_bootstrap(matrix+.02,matrix,repetitions=100)
    assert result['mean']==pytest.approx(.02)
    assert result['ci95_low']==pytest.approx(.02)
    assert result['ci95_high']==pytest.approx(.02)
    with pytest.raises(ValueError):
        reporting.crossed_bootstrap(matrix[:9])
