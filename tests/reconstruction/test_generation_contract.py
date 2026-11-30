import json
from pathlib import Path
import numpy as np
import pytest
from tsgeeg.reconstruction.io import atomic_json, write_once, canonical_sha
from tsgeeg.reconstruction.noise import noise_seed, shuffle_indices
from tsgeeg.reconstruction.evaluate import pearson_ranks, identity_rows
from tsgeeg.reconstruction.assets import checked_copy, ids_from


def test_noise_namespaces_and_shared_keys():
    a = noise_seed('formal','aircraft_carrier_06s',0)
    assert a == noise_seed('formal','aircraft_carrier_06s',0)
    assert len({a, noise_seed('development','aircraft_carrier_06s',0), noise_seed('formal','aircraft_carrier_06s',1)}) == 3
    p = shuffle_indices()
    assert np.array_equal(np.sort(p),np.arange(200))
    assert np.all(p != np.arange(200))
    assert np.array_equal(p,shuffle_indices())


def test_pessimistic_ties_and_official_two_way_identity():
    real=np.asarray([[1.,0.,-1.],[1.,0.,-1.],[-1.,0.,1.]])
    matrix,ranks,two_way=pearson_ranks(real,real)
    assert ranks.tolist() == [2,2,1]
    assert np.array_equal(two_way,(len(real)-ranks)/(len(real)-1))
    ids=identity_rows(ranks)
    assert ids['top1'].tolist() == [0,0,1]
    assert ids['mrr'].tolist() == [.5,.5,1]
    with pytest.raises(ValueError):pearson_ranks(np.zeros((3,4)),real)


def test_asset_copy_content_bound_and_order_identity(tmp_path):
    src,dst=tmp_path/'source',tmp_path/'new'/'copied'
    src.write_bytes(b'first')
    checked_copy(src,dst)
    src.write_bytes(b'changed')
    with pytest.raises(ValueError):checked_copy(src,dst)
    assert dst.read_bytes() == b'first'
    p=tmp_path/'ids.json'
    atomic_json(p,['a','a'])
    with pytest.raises(ValueError):ids_from(p)


def test_immutable_json_round_trip_tuples(tmp_path):
    p=tmp_path/'b.json'
    write_once(p,{'shape':(3,4)})
    write_once(p,{'shape':(3,4)})
    with pytest.raises(ValueError):write_once(p,{'shape':(3,5)})


def test_write_once_racing_conflicting_writers_cannot_overwrite(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    barrier = Barrier(8)
    target = tmp_path/'shared-noise.json'
    def worker(i):
        barrier.wait()
        try:
            write_once(target,{'noise_hash':str(i)})
            return i
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        winners=list(pool.map(worker,range(8)))
    winners=[x for x in winners if x is not None]
    assert len(winners)==1
    assert json.loads(target.read_text())=={'noise_hash':str(winners[0])}
    assert not list(tmp_path.glob('*.new'))
