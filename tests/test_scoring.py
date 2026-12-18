from pathlib import Path

import numpy as np
import pytest
import yaml

from src.combinations import uniform_sample,masks_to_binary,common_count
from src.scoring import FeatureNormalizer, ScoringEngine, diversify, weights, rank_indices
from src.scoring_analysis import top_percentiles


@pytest.fixture
def cfg():
    c = yaml.safe_load(Path("config.yaml").read_text())
    c["scoring"]["normalization"]["sample_size"] = 256
    return c


@pytest.mark.parametrize("method",["minmax","zscore","robust","logistic","percentile"])
def test_normalization(method):
    a = FeatureNormalizer(method).fit([np.nan,np.inf,1,1])
    assert np.all(a.transform([-1,0,2,1,np.nan])==.5)
    b = FeatureNormalizer(method,.05).fit(np.r_[np.arange(11),np.nan])
    y = b.transform([-1e20,0,5,10,1e20,np.nan,np.inf])
    assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1
    assert y[0]<=y[2]<=y[4] and y[-2]==y[-1]==.5


@pytest.mark.parametrize("w",[[1]*6,[1,-1,1,0,0,0],[np.inf]*6,[np.nan]*6,[0]*5])
def test_invalid_weights(w):
    with pytest.raises(ValueError):
        weights(w)


def test_weighted_score_zero_weights_and_explain(cfg):
    spec = [0.25,0.75,0,0,0,0]
    cfg["scoring"]["strategies"]["custom"] = dict(weights=spec)
    m = uniform_sample(80)
    engine = ScoringEngine(cfg,"custom").fit(masks_to_binary(m[:30]))
    x = engine.transform(m)
    assert len(x)==2
    expected = .25*x["historical_frequency"]+.75*x["recent_frequency"]
    engine.cfg["batch_size"]=7
    np.testing.assert_allclose(engine.score(m),expected,atol=1e-14)
    ranked,s = engine.rank(m,k=9)
    assert not np.isin(ranked,m[:30]).any()
    assert np.all(s[:-1]>=s[1:])
    assert engine.top_k(1)[0][0]==ranked[0]
    detail = engine.explain(ranked[2])
    assert detail["position"]==3
    assert sum(detail["contributions"].values())==pytest.approx(s[2])


def test_reverse_and_neutral(cfg):
    x = masks_to_binary(uniform_sample(50))
    m = uniform_sample(11,3)
    scores = []
    for d in [1,-1,0]:
        cfg["scoring"]["directions"]["weighted_recent"]=d
        scores.append(ScoringEngine(cfg,"recent_only").fit(x).score(m))
    np.testing.assert_allclose(scores[0]+scores[1],1)
    np.testing.assert_allclose(scores[2],.5)


def test_random_uniform_scope_and_seed(cfg):
    m = uniform_sample(60)
    x = masks_to_binary(m[:20])
    pure = ScoringEngine(cfg,"random_baseline").fit(x)
    filtered = ScoringEngine(cfg,"filtered_random").fit(x)
    assert len(pure.rank(m)[0])==60
    assert len(filtered.rank(m)[0])==40
    np.testing.assert_array_equal(pure.rank(m,8)[0],pure.rank(m[::-1],8)[0])


@pytest.mark.parametrize("ascending",[True,False])
def test_ties_and_percentiles(ascending):
    m = np.arange(30)[::-1]
    s = np.repeat(np.arange(3),10)
    idx = rank_indices(m,s,13,ascending)
    full = rank_indices(m,s,None,ascending)
    assert np.array_equal(idx,full[:13])
    assert np.all(np.diff(m[idx[:10]])>0)
    pct = top_percentiles(s,idx,ascending)
    np.testing.assert_allclose(pct,[100*((s<v).mean()+.5*(s==v).mean()) for v in s[idx]])
    a = rank_indices(m,s,13,ascending,"random",45)
    b = rank_indices(m,s,None,ascending,"random",45)
    np.testing.assert_array_equal(a,b[:13])


def test_diversity(cfg):
    m = uniform_sample(120)
    opts = dict(cfg["scoring"]["diversification"],count=7,penalty=.3,max_shared=10,
                min_hamming=8,min_diversity=.4)
    s = np.linspace(1,0,len(m))
    selected = diversify(m,s,opts)
    assert len(selected)==7
    for k,(i,v) in enumerate(selected):
        assert v<=s[i]
        for j,_ in selected[:k]:
            assert common_count(m[i],m[j])<=10


def test_logistic_preserves_extreme_order():
    norm = FeatureNormalizer("logistic").fit([0,1,2])
    a,b = norm.transform([3,4])
    assert .5<a<b<1


def test_random_is_independent_of_filter_config(cfg):
    cfg["filters"]["include_numbers"] = [1]
    cfg["filters"]["exclude_numbers"] = [1]
    m = uniform_sample(45)
    e = ScoringEngine(cfg,"random_baseline").fit(masks_to_binary(m))
    assert len(e.rank(m)[0])==45


def test_binary_scores_and_report_totals(cfg,tmp_path,monkeypatch):
    from src.scoring_analysis import run_scoring
    monkeypatch.chdir(tmp_path)
    cfg["scoring"]["save_scores"] = True
    m = uniform_sample(400)
    tables = run_scoring("ranking",masks_to_binary(m[:40]),cfg,tmp_path,"recent_only",m)
    scores = np.load(next(tmp_path.glob("scores_*.npy")),mmap_mode="r")
    assert len(scores)==360
    top = tables["scoring_top_combinations"]
    parts = tables["scoring_feature_contributions"]
    np.testing.assert_allclose(top.score,parts.groupby("posicao").contribuicao.sum())
    assert top.score.iloc[0]==scores["score"].max()
