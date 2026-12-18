import numpy as np
import pandas as pd
import pytest

from src.delays import build_delay_matrix
from src.delay_inference import analyze_delays, transition_counts


def analyze(rows, minimum=1):
    x = np.array(rows, dtype=np.uint8)
    if x.ndim == 1:
        x = x[:, None]
    return analyze_delays(x, build_delay_matrix(x), dict(
        min_observations=minimum, permutation_simulations=19,
        random_seed=7, significance_level=.05))


def test_next_draw_excludes_unknown_prefix_and_final_target():
    x = np.array([[0], [0], [1], [1], [0], [1], [0], [0]])
    n, hits = transition_counts(x, build_delay_matrix(x))
    np.testing.assert_array_equal(n, [[3, 2]])
    np.testing.assert_array_equal(hits, [[1, 1]])


def test_censored_spell_contributes_only_observed_failures():
    result = analyze([1, 1, 0, 1, 0, 0])
    s = result["delay_survival"].query("dezena == 1")
    assert s.em_risco.tolist() == [3, 2, 0]
    assert s.censuras_antes_do_teste.tolist() == [0, 0, 1]
    np.testing.assert_allclose(s.sobrevivencia, [1, 2/3, 1/3])
    np.testing.assert_allclose(s.uniforme, [1, .4, .16])
    np.testing.assert_allclose(s.individual, [1, .5, .25])


def test_final_appearance_is_censored_at_zero():
    s = analyze([1, 0, 1])["delay_survival"].query("dezena == 0")
    assert s.censuras_antes_do_teste.tolist() == [1, 0, 0]
    assert s.sobrevivencia.tolist() == [1, 1, 0]


@pytest.mark.parametrize("rows", [[0], [1], [0, 0, 1]])
def test_no_eligible_observations(rows):
    result = analyze(rows)
    assert result["delay_hazard"].empty
    assert result["delay_statistical_tests"].p_valor.isna().all()


def test_tail_and_wilson():
    h = analyze([1, 1, 0, 0, 1, 0, 1], 3)["delay_hazard_aggregated"]
    assert h.cauda.tolist() == [False, True]
    assert h.elegiveis.tolist() == [3, 3]
    assert h.sucessos.tolist() == [1, 2]
    assert h.fracassos.tolist() == [2, 1]
    assert h.wilson_pontual_inf.iloc[0] == pytest.approx(.06149, abs=.00001)
    assert h.wilson_pontual_sup.iloc[0] == pytest.approx(.79234, abs=.00001)


def test_pooled_reference_uses_exposures_and_permutations_repeat():
    rows = [[1,0], [1,0], [0,1], [1,0], [1,0]]
    result = analyze(rows)
    h = result["delay_hazard_aggregated"]
    assert h.individual.iloc[0] == pytest.approx((3*.8+.2)/4)
    tests = result["delay_statistical_tests"]
    pd.testing.assert_frame_equal(tests, analyze(rows)["delay_statistical_tests"])
    assert (tests.p_holm >= tests.p_valor).all()
    assert tests.p_valor.min() >= 1/20


def test_constant_series_boundary():
    result = analyze([1, 1, 1], 50)
    models = result["delay_model_comparison"]
    assert (models.query("modelo == 'individual'").log_loss == 0).all()
    assert result["delay_statistical_tests"].p_holm.isna().all()
