import numpy as np
import pandas as pd
import pytest

from src.backtesting import Candidates, Evaluation, predict
from src.combinations import common_count,uniform_sample,masks_to_binary
from src.evaluation import metrics,paired,comparisons,diagnostic,PMF,SUPPORT

OPTIONS = dict(bootstrap=999,random_seed=17,block_length=3)


def test_hypergeom_and_metrics():
    assert PMF.sum()==pytest.approx(1)
    assert PMF@SUPPORT==pytest.approx(9)
    assert PMF@(SUPPORT-9)**2==pytest.approx(1.5)
    m = metrics([5,9,11,11,15])
    assert m["n11"]==2 and m["n15"]==1
    assert m["melhor"]==15 and m["pior"]==5 and m["ge14"]==1


def test_pairing_and_holm():
    frame = pd.DataFrame([("test",t,name,9+d) for t in range(40)
                         for name,d in [("random_baseline",0),("a",1),("b",0)]],
                         columns=["fase","concurso","estrategia","media"])
    s = comparisons(frame,OPTIONS,["random_baseline"]).set_index("estrategia")
    assert s.loc["a","ic_inf"]==1 and s.loc["a","p_holm"]<.05
    assert s.loc["b","p_holm"]==1
    assert (s.p_holm>=s.p_value).all()


def test_rank_filter_and_sample():
    x = uniform_sample(10)
    c = Candidates(x,np.arange(10)[:,None],np.ones(10,bool),False,10)
    f = Evaluation(10,0,10,c,int(x[-1]),common_count(x,x[-1]),np.array([9]),True,"{}")
    spec = {"w":[1]}
    idx,s = predict(c,spec,3)
    def report():
        return diagnostic(f,spec,0,s,idx,{"ties":"deterministic"})
    assert np.isnan(report()["posicao"]) and np.isnan(report()["mrr"])
    c.full = True
    assert report()["posicao"]==1 and report()["mrr"]==1
    f.passed = False
    c.approved[-1] = False
    idx,s = predict(c,spec,3)
    assert report()["filtrada"] and report()["percentil"]==0 and not report()["hit_rate_k"]


def test_synthetic_signals_and_uniform_control():
    # Previsões congeladas antes do alvo. Frequências estimadas só no treino.
    rng = np.random.default_rng(9)
    uniform = uniform_sample(1600,12)
    biased = np.bitwise_or(np.uint32((1<<14)-1),
                           np.uint32(1)<<rng.integers(14,25,1600,dtype=np.uint32))
    def marginal_test(masks):
        train = masks_to_binary(masks[:400])
        fav = np.argsort(train.mean(0))[-15:]
        choice = sum(1<<int(i) for i in fav)
        return paired(common_count(masks[400:],choice).astype(float)-9,OPTIONS)
    assert marginal_test(biased)["ic_inf"]>4
    assert abs(marginal_test(uniform)["diferenca"])<.15
    dependent = np.repeat(uniform[:800],2)
    def persistence(x):
        return paired(common_count(x[1:],x[:-1]).astype(float)-9,OPTIONS)
    assert persistence(dependent)["ic_inf"]>2
    assert abs(persistence(uniform)["diferenca"])<.15
