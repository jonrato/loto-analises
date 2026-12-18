from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import label

from src.distributions import (
    GROUPS, UNIVERSE, exact_references, extract_features, fit_references,
    structural_measures, sum_law, to_masks, hypergeom_law,
)
from src.structural_analysis import compare_distribution

FIRST = np.arange(1,16)
LAST = np.arange(11,26)


def test_full_rows_and_linear_boundary():
    v = extract_features(FIRST).iloc[0]
    assert (v.soma,v.pares,v.impares)==(120,7,8)
    assert (v.linhas_conjuntas,v.colunas_conjuntas)==(55500,33333)
    assert (v.linhas_cheias,v.linhas_vazias,v.colunas_cheias)==(3,2,0)
    assert (v.moldura,v.miolo)==(9,6)
    assert (v.diagonal_principal,v.diagonal_secundaria)==(3,3)
    assert (v.adj_horizontal,v.adj_vertical,v.adj_diagonal)==(12,10,16)
    assert (v.componentes,v.consecutivos,v.sequencias)==(1,14,1)
    assert v.comprimentos=="15" and v.variancia_intervalos==0
    assert v.centro_coluna==3 and v.centro_linha==2


def test_extreme_columns_and_parities():
    columns = np.arange(1,26).reshape(5,5)[:,:3].ravel()
    even = np.r_[np.arange(2,26,2),1,3,5]
    odd = np.r_[np.arange(1,26,2),2,4]
    d = extract_features([columns,even,odd,LAST])
    assert d.colunas_cheias[0]==3 and d.colunas_vazias[0]==2
    assert d.adj_horizontal[0]==10 and d.adj_vertical[0]==12
    assert d.pares.tolist()[1:3]==[12,2]
    assert d.soma[3]==270
    assert d.comprimentos[0]=="3 3 3 3 3"


def test_border_and_center():
    board = np.arange(1,26).reshape(5,5)
    center = board[1:4,1:4].ravel()
    border = np.setdiff1d(board,center)
    t = extract_features([border[:-1],np.r_[center,border[:6]]])
    assert t.moldura.tolist()==[15,6]
    assert t.miolo.tolist()==[0,9]


def test_batch_mask_and_independent_components():
    rng = np.random.default_rng(12)
    rows = np.array([rng.choice(25,15,replace=False)+1 for _ in range(35)])
    t = extract_features(rows,batch_size=7)
    pd.testing.assert_frame_equal(t,extract_features(to_masks(rows),bitmask=True))
    pd.testing.assert_frame_equal(t.iloc[:1],extract_features(rows[0]))
    for row,v in zip(rows,t.itertuples()):
        board = np.isin(np.arange(1,26),row).reshape(5,5)
        assert v.componentes==label(board)[1]
        assert v.intervalos==" ".join(map(str,np.diff(sorted(row))))
        assert v.sequencias+v.consecutivos==15
        assert v.isoladas==v.sequencias_1
        assert v.sequencias==sum(getattr(v,f"sequencias_{k}") for k in range(1,6))+v.sequencias_6_mais


@pytest.mark.parametrize("row",[FIRST[:-1],FIRST+11,FIRST-1,[1]*15,FIRST.astype(float)])
def test_invalid_candidates(row):
    with pytest.raises(ValueError):
        extract_features(row)


@pytest.mark.parametrize("bits",[0,1<<25,-1,3.0])
def test_invalid_mask(bits):
    with pytest.raises(ValueError):
        extract_features(bits,bitmask=True)


def test_exact_laws():
    refs = exact_references()
    assert all(np.isclose(law.sum(),1) and (law>0).all() for law in refs.values())
    s = refs["soma"]
    assert np.allclose(s,s[::-1])
    assert s[120]==s[270]==1/UNIVERSE
    assert s.index.to_numpy()@s.to_numpy()==pytest.approx(195)
    assert ((s.index.to_numpy()-195)**2)@s.to_numpy()==pytest.approx(325)
    assert refs["pares"][2]==pytest.approx(comb(12,2)/UNIVERSE)
    assert refs["linhas_conjuntas"][33333]==pytest.approx(10**5/UNIVERSE)
    assert refs["intervalo"][1]==pytest.approx(.6)
    assert refs["sequencias"][1]==pytest.approx(11/UNIVERSE)
    pd.testing.assert_series_equal(refs["linhas_conjuntas"],refs["colunas_conjuntas"])


def test_cutoff_and_optional_patterns():
    disabled = dict.fromkeys(GROUPS,False)
    t = extract_features([FIRST,FIRST,LAST],groups=disabled)
    assert not {"primos","final_0","amplitude","centro_coluna"}.intersection(t)
    laws = {"soma":sum_law(),"pares":hypergeom_law(12)}
    ref = fit_references(t,laws,stop=2)
    a = structural_measures(t.tail(1),ref)
    assert a.soma_empirica.iloc[0]==0 and a.soma_razao.iloc[0]==0
    assert a.soma_teorica.iloc[0]==1/UNIVERSE
    assert a.soma_desvio_teorica.iloc[0]==pytest.approx(75)
    t.loc[2,"soma"]=120
    pd.testing.assert_frame_equal(ref["soma"],fit_references(t,laws,stop=2)["soma"])


def test_rare_groups_and_zero_distance():
    t = pd.DataFrame(dict(contagem=[1,9,9,1],empirica=[.05,.45,.45,.05],teorica=[.05,.45,.45,.05]))
    d,s = compare_distribution("pares",t)
    assert d.grupo_teste.tolist()==[1,1,2,2]
    assert s["p_value"]==1 and s["tv"]==s["js_bits"]==0
