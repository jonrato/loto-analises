from pathlib import Path

import numpy as np
import pytest
import yaml

from src.combinations import uniform_sample, masks_to_binary
from src.features import FeatureContext, FeatureExtractor, cached_arrays, _association_lookup
from src.correlations import PAIRS,TRIOS
from src.scoring import ScoringEngine


def config():
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    cfg["scoring"]["normalization"]["sample_size"] = 100
    return cfg


@pytest.mark.parametrize("ids",[PAIRS,TRIOS])
def test_association_tables_match_direct_means(ids):
    m = uniform_sample(27,9)
    x = masks_to_binary(m)
    weights = np.random.default_rng(22).normal(size=ids.shape[1])
    means = []
    for row in x:
        means.append(weights[row[ids].all(axis=0)].mean())
    np.testing.assert_allclose(_association_lookup(ids,weights)(m),means,atol=1e-14)


def test_optional_fields_and_shrinkage():
    x = masks_to_binary(uniform_sample(65,82))
    c = FeatureContext(config(),x,stop=40)
    assert np.all(abs(c.numbers["regularized"]-.6)<=abs(x[:40].mean(0)-.6)+1e-14)
    np.testing.assert_allclose(c.numbers["rate_10"],x[30:40].mean(0))
    np.testing.assert_allclose(c.numbers["delta_500"],0)
    req = dict(historical_frequency=["frequency__sum","frequency__max","frequency__min","frequency__std"],
               recent_frequency=["ema","trend","recent_z_10"],relative_delay=["delay","hazard","survival","rarity"],
               repetition=["repeat_ratio_5","repeat_count_1","after_hit","after_miss"],
               correlation=["pair_residual","pair_phi","trio_frequency","temporal"])
    e = FeatureExtractor(c,req)
    m = uniform_sample(12,10)
    result = e.transform(m)
    for g,fields in e.transform(m[0]).items():
        for name,v in fields.items():
            np.testing.assert_allclose(v[0],result[g][name][0])
    assert (result["relative_delay"]["hazard"]<=1).all()
    assert np.isclose(result["historical_frequency"]["frequency__sum"][0],x[:40].mean(0)@masks_to_binary(m[0])[0])


def test_cache_corruption_and_version(tmp_path):
    options = dict(enabled=True,directory=str(tmp_path))
    def build():
        return dict(x=np.arange(5))
    assert not cached_arrays(options,b"a",build)[1]
    assert cached_arrays(options,b"a",build)[1]
    next(tmp_path.glob("*.npz")).write_bytes(b"bad")
    restored,hit = cached_arrays(options,b"a",build)
    assert not hit and restored["x"].tolist()==list(range(5))
    assert not cached_arrays(options,b"b",build)[1]


def test_future_draws_do_not_change_scores(tmp_path):
    cfg = config()
    cfg["scoring"]["cache"]["directory"] = str(tmp_path)
    x = masks_to_binary(uniform_sample(55,9))
    m = uniform_sample(40,3)
    first = ScoringEngine(cfg).fit(x,stop=30)
    a = first.transform(m,cache=True)
    x[30:] = masks_to_binary(uniform_sample(25,11))
    second = ScoringEngine(cfg).fit(x,stop=30)
    b = second.transform(m,cache=True)
    assert first.context.key==second.context.key
    assert second.context.cache_hits==2
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_array_equal(first.score(m),second.score(m))
    assert FeatureContext(cfg,x,31).key!=first.context.key
    assert second.pipeline.settings["exclude_previous_draws"]["distintas"]==30
