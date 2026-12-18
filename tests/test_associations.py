import numpy as np
import pandas as pd
import pytest

from src.association_tests import adjust
from src.correlations import (joint_probability, counts, contemporary, cross_stats,
                              temporal, switch_round, PAIRS, TRIOS, global_tests)
from src.repetitions import (LAW, PMF, repetitions, transitions, conditional,
                             analyze_repetitions)
from src.features import candidate_features, fit_associations, POSITIONS


def sample(n=50):
    u = np.random.default_rng(11).random((n,25))
    return (u <= np.sort(u)[:,14,None]).astype(np.uint8)


def test_uniform():
    assert LAW.mean() == 9
    assert LAW.var() == pytest.approx(1.5)
    assert PMF.sum() == pytest.approx(1)
    assert joint_probability(2) == pytest.approx(.35)
    assert joint_probability(3) == pytest.approx(.35*13/23)
    assert joint_probability(2)/.36 == pytest.approx(35/36)
    assert (joint_probability(2)-.36)/.24 == pytest.approx(-1/24)


def test_repeated_draws():
    a = np.arange(25)<15
    b = np.arange(25)>=10
    x = np.array([a,b,a,a], dtype=np.uint8)
    assert repetitions(x).tolist() == [5,5,15]
    assert repetitions(x,2).tolist() == [15,5]
    t = transitions(repetitions(x))
    assert t.loc[0,"p_15"] == .5
    assert t.loc[0,"n_5"] == 1
    assert np.isnan(t.loc[1,"p_5"])
    c = conditional(x)
    assert c.iloc[-1].p_presente == pytest.approx(25/45)
    assert c.iloc[-1].p_ausente == pytest.approx(20/30)
    assert c.iloc[0].p_presente == .5
    with pytest.raises(ValueError):
        repetitions(x,0)


def test_windows_and_history():
    x = sample()
    result = analyze_repetitions(x,np.arange(1,51),[10,30,500],
        dict(repetition_max_lag=2,repetition_permutations=9,random_seed=1))
    assert result["repetition_by_window"].n.tolist()==[9,29,49]
    assert result["repetition_history"].query("lag == 2").concurso.min()==3
    b = result["repetition_statistical_tests"].iloc[-1]
    assert b.efeito == pytest.approx(repetitions(x,2).mean()-b.referencia)


def test_no_overflow_or_asymmetry():
    x = np.tile(sample(1),(1025,1))
    pair, trio = counts(x)
    np.testing.assert_array_equal(pair,pair.T)
    assert pair.max()==trio.max()==1025
    assert pair[tuple(PAIRS)].sum()==1025*105
    assert trio.sum()==1025*455


def test_joint_probabilities():
    x = sample()
    pairs, triples = contemporary(x)
    assert (len(pairs),len(triples))==(300,2300)
    a,b,c = x[:,:3].T
    assert pairs.iloc[0].p_a_dado_b == pytest.approx((a*b).sum()/b.sum())
    assert pairs.iloc[0].phi == pytest.approx(np.corrcoef(a,b)[0,1])
    assert triples.iloc[0].p_c_dado_ab == pytest.approx((a*b*c).sum()/(a*b).sum())
    assert triples.iloc[0].contagem == (a*b*c).sum()


def test_direction_and_lags():
    x = np.array([[1,0],[1,1],[0,1],[0,0],[1,0]])
    left,right,joint,phi = cross_stats(x,1)
    assert joint[0,1]==2 and joint[1,0]==0
    assert phi[0,1]==1
    cfg = dict(temporal_lags=[1,2],temporal_permutations=10,random_seed=1)
    t = temporal(x,cfg)
    assert len(t)==4 and (t.a!=t.b).all()
    assert t.iloc[2].sucessos == 1
    assert t.iloc[0].p_b_dado_a == 1
    pd.testing.assert_frame_equal(t,temporal(x,cfg))


def test_corrections():
    df = adjust(pd.DataFrame(dict(p_value=[.02,.001,.5,np.nan])))
    np.testing.assert_allclose(df.p_holm,[.04,.003,.5,np.nan])
    np.testing.assert_allclose(df.p_bh,[.03,.003,.5,np.nan])


def test_margins_and_seed():
    x = sample(51)
    y = x.copy()
    switch_round(y,np.random.default_rng(11))
    assert not np.array_equal(x,y)
    for axis in [0,1]:
        np.testing.assert_array_equal(x.sum(axis),y.sum(axis))
    cfg = dict(random_seed=7,uniform_simulations=5,margin_simulations=5,burn_in=3,thinning=2)
    tables = contemporary(x)
    pd.testing.assert_frame_equal(global_tests(x,tables,cfg),global_tests(x,tables,cfg))


def test_feature_cutoff_and_batches():
    x = sample()
    candidates = np.array([np.where(row)[0]+1 for row in x[39:43]])
    before = candidate_features(candidates,fit_associations(x,stop=40),batch_size=1)
    x[40:] = 0
    after = candidate_features(candidates[:,::-1],fit_associations(x,stop=40))
    for key in before:
        np.testing.assert_allclose(before[key],after[key])
    assert before["repeticoes"][0]==15
    assert POSITIONS[2].shape==(2,105)
    assert POSITIONS[3].shape==(3,455)
    for key, t in zip(["lift_pares","lift_trios"],contemporary(x[:40])):
        cols = ["a","b"] if key=="lift_pares" else ["a","b","c"]
        mask = t[cols].isin(candidates[0]).all(axis=1)
        assert before[key][0] == pytest.approx(t.loc[mask,"lift_corrigido"].mean())
    with pytest.raises(ValueError):
        candidate_features(np.ones((1,15),dtype=int),fit_associations(x[:40]))


def test_temporal_feature_excludes_self_and_uses_correct_origin():
    x = sample()
    fitted = fit_associations(x,lag=3)
    numbers = np.flatnonzero(x[-1])
    result = candidate_features([numbers+1],fitted)
    diffs = []
    for a in np.flatnonzero(x[-3]):
        for b in numbers:
            if a != b:
                target = x[3:,b]
                diffs.append(target[x[:-3,a]==1].mean()-target.mean())
    assert result["diferenca_temporal"][0] == pytest.approx(np.mean(diffs))


def test_independent_report_sections(tmp_path):
    from src.association_report import write_association_report
    x = sample()
    cfg = dict(random_seed=7,uniform_simulations=4,margin_simulations=4,burn_in=3,
               thinning=2,temporal_permutations=5,temporal_lags=[1],
               repetition_max_lag=3,repetition_permutations=3,significance_level=.05)
    path = tmp_path/"test.md"
    contests = pd.Series(range(1,51))
    reps = analyze_repetitions(x,contests,[10],cfg)
    pairs, triples = contemporary(x)
    corr = dict(pair_correlations=pairs,trio_correlations=triples,
                temporal_cross_correlations=temporal(x,cfg),
                correlation_statistical_tests=global_tests(x,[pairs,triples],cfg))
    for tables in [corr,reps,corr]:
        write_association_report(tables,cfg,contests,path)
    text = path.read_text()
    assert text.count("## Repetições")==text.count("## Associações")==1
