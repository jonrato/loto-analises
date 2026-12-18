from copy import deepcopy
from inspect import signature

import numpy as np
import pytest
import yaml

from src.backtesting import split, interval, origins, prepare, predict, strategy_specs
from src.combinations import uniform_sample, masks_to_binary
from src.scoring import ScoringEngine


@pytest.fixture
def config(tmp_path):
    cfg = yaml.safe_load(open("config.yaml"))
    b = cfg["backtesting"]
    b.update(k=5,min_training=10)
    b["cache"]["directory"] = str(tmp_path)
    b["modes"]["FAST"]["candidates"] = 100
    cfg["scoring"]["normalization"]["sample_size"] = 80
    cfg["scoring"]["enabled"]["distribution"] = False
    return cfg


def test_split_and_origins(config):
    opts = config["backtesting"]
    assert split(100,opts)==dict(train=(0,60),validation=(60,80),test=(80,100))
    assert interval(100,opts,"validation")==range(60,80)
    assert list(origins(range(30,32),opts))==[(30,0,30),(31,0,31)]
    opts.update(window="rolling",rolling_size=15,refit_every=2)
    assert list(origins(range(30,33),opts))==[(30,15,30),(31,15,30),(32,17,32)]


def test_cache_prefix_and_future(config,tmp_path):
    u = uniform_sample(100,11)
    config["backtesting"]["modes"]["FAST"]["candidates"] = None
    x = masks_to_binary(u[:40])
    def fold():
        return prepare(x,[20],config,u)[0]
    first = fold()
    pool = first.candidates
    assert not pool.approved[:20].any() and pool.approved[20:].all()
    e = ScoringEngine(config).fit(x,20)
    spec = strategy_specs(config)["original_weights"]
    idx,s = predict(pool,spec,5)
    np.testing.assert_allclose(s,e.score(u),atol=1e-7)
    assert "hits" not in signature(predict).parameters
    x[20:] = masks_to_binary(uniform_sample(20,100))
    second = fold()
    assert second.truth!=first.truth
    np.testing.assert_array_equal(idx,predict(second.candidates,spec,5)[0])
    assert not np.array_equal(second.hits,first.hits)
    x[22:] = masks_to_binary(uniform_sample(18,102))
    assert np.all(fold().candidates.components==pool.components)
    path = next(tmp_path.glob("fold-*.npy"))
    path.unlink()
    path.write_bytes(b"invalid")
    rebuilt = fold()
    np.testing.assert_allclose(predict(rebuilt.candidates,spec,5)[1],s)
    config["scoring"]["normalization"]["method"]="robust"
    fold()
    assert len(list(tmp_path.glob("fold-*.npy")))==2


def test_random_distinct_without_forcing_target(config):
    u = uniform_sample(250,100)
    x = masks_to_binary(uniform_sample(60,55))
    a,b = prepare(x,[20,21],config,u)
    assert len(np.unique(a.candidates.masks))==100
    assert a.truth not in a.candidates.masks
    spec = strategy_specs(config)["random_baseline"]
    idx = predict(a.candidates,spec,5,99)[0]
    np.testing.assert_array_equal(idx,predict(a.candidates,spec,5,99)[0])
    assert not np.array_equal(idx,predict(b.candidates,spec,5,99)[0])
