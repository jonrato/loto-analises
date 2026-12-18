import json

import numpy as np
import pandas as pd
import pytest

from src.combinations import uniform_sample, combination_to_mask, common_count, UNIVERSE
from src.distributions import extract_features
from src.filters import FilterPipeline, fit_pipeline, LIMITS, HISTORY
from src.filter_coverage import coverage

A = combination_to_mask(range(1,16))
B = combination_to_mask(range(11,26))
C = combination_to_mask(range(2,17))
H = np.array([A,B,A,C],dtype=np.uint32)
OPTIONS = dict(min_history=2,sample_size=100,seed=11)


def limited(name,**rule):
    return {HISTORY:False,"limits":{name:dict(enabled=True,**rule)}}


def test_exclusion_order_duplicates_and_cutoff():
    p = fit_pipeline(H,{},stop=3)
    assert p.settings[HISTORY]==dict(distintas=2,duplicadas=1)
    assert p.apply([combination_to_mask(range(15,0,-1)),B,C]).tolist()==[C]
    p.enable(HISTORY,False)
    assert p.mask(H).all()
    assert not p.mask(H,HISTORY)[0]


@pytest.mark.parametrize("name",list(LIMITS))
def test_rule_matches_structural_extraction(name):
    x = uniform_sample(71)
    df = extract_features(x,bitmask=True)
    if name=="repeticoes":
        ref = common_count(x,C)
    elif name in ("linhas","colunas"):
        ref = df[[f"{name[:-1]}_{i}" for i in range(1,6)]].to_numpy()
    else:
        ref = df[name].to_numpy()
    lo,hi = np.percentile(ref,[20,80]).astype(int)
    if ref.ndim==2:
        lo,hi = 2,4
    expected = (ref>=lo)&(ref<=hi)
    if ref.ndim==2:
        expected = expected.all(axis=1)
    p = fit_pipeline(H,limited(name,min=int(lo),max=int(hi)))
    np.testing.assert_array_equal(p.mask(x),expected)
    result = list(p.approved_batches(x,8))
    assert p.final_count==expected.sum()
    if result:
        np.testing.assert_array_equal(np.concatenate(result),x[expected])


def test_required_and_excluded():
    cfg = {HISTORY:False,"include_numbers":[1,2],"exclude_numbers":[25]}
    p = fit_pipeline(H,cfg)
    assert p.apply(H).tolist()==[A,A]
    cfg["limits"] = {"soma":dict(enabled=False,min=999)}
    assert fit_pipeline(H,cfg).apply(H).tolist()==[A,A]


@pytest.mark.parametrize("cfg",[
    {"include_numbers":[1],"exclude_numbers":[1]},
    {"exclude_numbers":list(range(1,12))},
    limited("pares",min=9,max=7),
    limited("linhas",max=2),
    limited("soma",mode="adaptive",lower=.9,upper=.1),
    {"limits":{"pares":dict(enabled=True,min=10),"impares":dict(enabled=True,min=9)}},
    {"order":["inexistente"]},
])
def test_conflicts(cfg):
    with pytest.raises(ValueError):
        fit_pipeline(H,cfg)


def test_overlap_and_empty_audit():
    p = FilterPipeline()
    p.register("one",lambda x:x==A).register("two",lambda x:x!=A)
    p.reorder(["two","one"])
    assert list(p.approved_batches(H,2))==[]
    assert p.empty_at=="one" and p.final_count==0
    assert p.stats.recebidas.tolist()==[4,2]
    list(p.approved_batches(H,3,individual=True))
    assert p.stats.recebidas.tolist()==[4,4]
    assert p.stats.aprovadas.tolist()==[2,2]


def test_adaptive_window_rounding():
    cfg = limited("soma",mode="adaptive",window=2,lower=.25,upper=.75)
    p = fit_pipeline(H,cfg,stop=3)
    assert (p.settings["soma"]["min"],p.settings["soma"]["max"])==(157,233)
    assert not p.mask([C])[0]


def test_historical_coverage():
    d,s = coverage(H,np.arange(4),{},OPTIONS)
    assert d.aceita_conjunto.tolist()==[True,True,False,True]
    assert d.rejeitada_por.iloc[2]==HISTORY
    assert d.fracao_conjunto.iloc[-1]==1-2/UNIVERSE
    assert s.cobertura.iloc[-1]==.75


def test_no_future_information():
    cfg = limited("soma",mode="adaptive",lower=0,upper=1)
    cfg[HISTORY] = True
    x = np.array([A,C,B,A])
    d,s = coverage(x,np.arange(4),cfg,OPTIONS)
    assert d.concurso.tolist()==[2,3]
    assert json.loads(d.configuracao.iloc[0])["soma"]["max"]==135
    assert d.rejeitada_por.iloc[0]=="soma"
    assert s.metodo.iloc[-1]=="amostra uniforme"
    x[3] = C
    other,_ = coverage(x,np.arange(4),cfg,OPTIONS)
    pd.testing.assert_series_equal(d.iloc[0],other.iloc[0])


def test_no_rules():
    p = fit_pipeline([],{HISTORY:False})
    np.testing.assert_array_equal(np.concatenate(list(p.approved_batches(H,1))),H)
    d,_ = coverage(H,np.arange(4),{HISTORY:False},OPTIONS)
    assert d.aceita_conjunto.all() and (d.fracao_conjunto==1).all()


def test_structural_chain_and_saved_candidates(tmp_path):
    from src.combination_engine import audit
    cfg = {HISTORY:False,"include_numbers":[11],"limits":{
        "pares":dict(enabled=True,min=7),"impares":dict(enabled=True,max=8),
        "soma":dict(enabled=True,min=130),"maior_sequencia":dict(enabled=True,min=3)}}
    options = dict(batch_size=2,save_approved=True,audit=dict(individual=True))
    report,individual = audit(H,H,cfg,options,tmp_path)
    assert report.aprovadas.iloc[-1]==2
    assert (individual.recebidas==4).all()
    np.testing.assert_array_equal(np.load(tmp_path/"approved_combinations.npy"),[B,C])


def test_adaptive_repetitions_use_internal_transitions():
    cfg = limited("repeticoes",mode="adaptive",window=2,lower=.1,upper=.9)
    p = fit_pipeline(H,cfg,stop=3)
    assert p.settings["repeticoes"]["max"]==5
    assert p.apply([B,C]).tolist()==[B]
