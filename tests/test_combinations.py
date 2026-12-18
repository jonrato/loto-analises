import json

import numpy as np
import pytest

from src.combinations import (
    combination_to_mask, mask_to_combination, binary_to_masks, masks_to_binary,
    intersection, hamming_distance, common_count, bit_count, validate_masks,
    uniform_sample, batches, top_scored, load_universe, UNIVERSE,
)


def test_bit_order_and_unsigned_roundtrip():
    row = [25,*range(1,15)]
    mask = combination_to_mask(row)
    assert mask==2**24+2**14-1 and isinstance(mask,np.uint32)
    np.testing.assert_array_equal(mask_to_combination(mask),sorted(row))
    values = uniform_sample(53)
    np.testing.assert_array_equal(binary_to_masks(masks_to_binary(values)),values)


@pytest.mark.parametrize("row",[list(range(1,15)),[1]*15,list(range(15)),list(range(12,27)),np.ones(15)])
def test_bad_numbers(row):
    with pytest.raises(ValueError):
        combination_to_mask(row)


@pytest.mark.parametrize("mask",[-1,0,1<<25,(1<<32)+32767,3.5])
def test_bad_masks(mask):
    with pytest.raises(ValueError):
        validate_masks(mask)


def test_bad_binary():
    with pytest.raises(ValueError):
        binary_to_masks(np.full((1,25),.6))


def test_intersections():
    a,b = combination_to_mask(range(1,16)),combination_to_mask(range(11,26))
    assert bit_count(a)==15
    assert intersection(a,b)==31<<10
    assert common_count(a,b)==5 and hamming_distance(a,b)==20
    np.testing.assert_array_equal(common_count([a,b],b),[5,15])


def test_samples_batches_top():
    a = uniform_sample(41,seed=3,batch_size=7)
    np.testing.assert_array_equal(a,uniform_sample(41,seed=3))
    assert (bit_count(a)==15).all()
    assert [len(x) for x in batches(a,10)]==[10,10,10,10,1]
    best = top_scored([(a[:20],np.arange(20)),(a[20:],np.arange(20,41))],3)
    np.testing.assert_array_equal(best["mask"],a[-3:][::-1])
    np.testing.assert_array_equal(best["score"],[40,39,38])


@pytest.mark.integration
def test_full_universe_cache_and_recovery(tmp_path):
    u = load_universe(tmp_path)
    assert isinstance(u,np.memmap) and not u.flags.writeable
    assert u.dtype==np.uint32 and len(u)==UNIVERSE==3268760
    assert (u[1:]>u[:-1]).all() and (bit_count(u)==15).all()
    meta = tmp_path/"metadata.json"
    info = json.loads(meta.read_text())
    np.testing.assert_array_equal(load_universe(tmp_path,mmap=False),u)
    assert json.loads(meta.read_text())==info
    del u
    with (tmp_path/"all_combinations.npy").open("r+b") as f:
        f.seek(-4,2)
        f.write(bytes(4))
    assert load_universe(tmp_path)[-1]==32767<<10
    meta.write_text('{"format_version": 0}')
    assert load_universe(tmp_path)[0]==32767
    assert json.loads(meta.read_text())["sha256"]==info["sha256"]


@pytest.mark.performance
def test_full_benchmarks(tmp_path):
    from src.combination_engine import benchmarks
    u = load_universe(tmp_path)
    result = benchmarks(u,uniform_sample(12),dict(batch_size=100000,
                        cache=dict(directory=tmp_path,mmap=True)))
    assert len(result)==7
    assert (result.mascaras==UNIVERSE).all() and (result.segundos>0).all()
