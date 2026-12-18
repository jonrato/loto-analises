"""Referências derivadas independentemente dos geradores e arquivos exportados."""
from fractions import Fraction
from math import comb
import numpy as np
import pandas as pd
import pytest

from src.association_tests import adjust
from src.correlations import joint_probability
from src.distributions import UNIVERSE,sum_law
from src.delays import EXPECTED_PROBABILITY,build_delay_matrix
from src.delay_inference import transition_counts,survival_table
from src.repetitions import PMF


def test_counting_and_covariance():
    assert UNIVERSE==3268760==comb(25,10)
    p,p2,p3 = [Fraction(comb(25-j,15-j),UNIVERSE) for j in (1,2,3)]
    assert float(p)==EXPECTED_PROBABILITY==.6
    assert p2==Fraction(7,20) and p3==Fraction(91,460)
    assert joint_probability(3)==pytest.approx(float(p3))
    assert (p2-p*p)/(p*(1-p))==Fraction(-1,24)
    assert p2/(p*p)==Fraction(35,36)
    assert (1-p)/p==Fraction(2,3)
    # Soma de variâncias e covariâncias dos indicadores ponderados.
    for vals,mean,var in [(range(1,26),195,325),([1]*15+[0]*10,9,Fraction(3,2))]:
        v2 = sum(i*i for i in vals)
        assert p*sum(vals)==mean
        assert v2*p*(1-p)+(sum(vals)**2-v2)*(p2-p*p)==var
    for hits,mass in enumerate(PMF,5):
        assert mass==pytest.approx(comb(15,hits)*comb(10,hits-5)/UNIVERSE)
    assert sum_law()[121]==pytest.approx(1/UNIVERSE)


def test_independent_censoring_and_adjustment():
    x = np.array([[0,0,1,0,1,0,0,0,1,0,0]]).T
    d = build_delay_matrix(x)
    n,h = transition_counts(x,d)
    t = survival_table(n,h,x.mean(0),d[-1]).query("dezena==1")
    # Intervalos completos 1 e 3 e censura após duas falhas observadas.
    np.testing.assert_allclose(t.sobrevivencia,[1,1,2/3,2/3,0])
    assert n.sum()==8 and h.sum()==2
    df = adjust(pd.DataFrame({"p_value":[.004,.05,.02,.5]}))
    np.testing.assert_allclose(df.p_holm,[.016,.1,.06,.5])
    np.testing.assert_allclose(df.p_bh,[.016,1/15,.04,.5])
