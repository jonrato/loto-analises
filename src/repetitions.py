"""Interseções entre concursos e testes de aderência e ordem temporal."""
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, chisquare

from .association_tests import adjust, ratio
from .statistics import TOTAL_NUMBERS, DRAW_SIZE

SUPPORT = np.arange(2*DRAW_SIZE-TOTAL_NUMBERS, DRAW_SIZE+1)
LAW = hypergeom(TOTAL_NUMBERS, DRAW_SIZE, DRAW_SIZE)
PMF = LAW.pmf(SUPPORT)


def repetitions(x, lag=1):
    if not 0 < lag < len(x):
        raise ValueError("Lag inválido")
    return (x[lag:]*x[:-lag]).sum(1, dtype=int)


def describe(r):
    q = np.percentile(r, [5, 25, 50, 75, 95])
    return dict(n=len(r), media=r.mean(), mediana=q[2], moda=np.bincount(r).argmax(),
                variancia=r.var(), desvio_padrao=r.std(), minimo=r.min(), maximo=r.max(),
                p05=q[0], p25=q[1], p75=q[3], p95=q[4])


def transitions(r):
    m = np.zeros((len(SUPPORT),)*2, dtype=int)
    np.add.at(m, (r[:-1]-SUPPORT[0], r[1:]-SUPPORT[0]), 1)
    t = pd.DataFrame(m, columns=[f"n_{k}" for k in SUPPORT])
    t.insert(0, "origem", SUPPORT)
    t[[f"p_{k}" for k in SUPPORT]] = ratio(m, m.sum(1, keepdims=True))
    return t


def conditional(x):
    a, b = x[:-1], x[1:]
    def totals(v):
        return np.r_[v.sum(axis=0, dtype=int), v.sum(dtype=int)]
    n1, n0 = totals(a), totals(1-a)
    h1, h0 = totals(a*b), totals((1-a)*b)
    p1, p0 = ratio(h1,n1), ratio(h0,n0)
    return pd.DataFrame(dict(dezena=np.r_[1:x.shape[1]+1, 0], n_presente=n1,
        n_ausente=n0, sucessos_presente=h1, sucessos_ausente=h0,
        p_presente=p1, p_ausente=p0, diferenca=p1-p0))


def goodness(r):
    observed = np.bincount(r, minlength=DRAW_SIZE+1)[SUPPORT]
    expected = len(r)*PMF
    # Agrupamento definido apenas pelas contagens esperadas.
    starts = [0]
    for i in range(1,len(expected)):
        if expected[starts[-1]:i].sum() >= 5 and expected[i:].sum() >= 5:
            starts.append(i)
    stat, p = (chisquare(np.add.reduceat(observed,starts), np.add.reduceat(expected,starts))
               if len(starts)>1 else (np.nan,np.nan))
    return dict(chi2=stat, gl=len(starts)-1, p_value=p,
                cohen_w=np.sqrt(stat/len(r)), tv=.5*np.abs(observed/len(r)-PMF).sum())


def temporal_tests(x, lags, runs, seed):
    """Permuta linhas inteiras codificadas em 25 bits para medir interseções."""
    masks = x.astype(np.uint32) @ (np.uint32(1) << np.arange(x.shape[1],dtype=np.uint32))
    # Tabela de popcount de 16 bits também funciona em NumPy 1.x.
    bits = np.array([i.bit_count() for i in range(65536)], dtype=np.int8)
    freq = x.sum(0,dtype=float)
    baseline = (freq @ (freq-1))/(len(x)*(len(x)-1))
    def means(y):
        values = []
        for lag in lags:
            overlap = y[lag:] & y[:-lag]
            values.append((bits[overlap & 65535]+bits[overlap >> 16]).mean())
        return np.array(values)
    rng = np.random.default_rng(seed)
    obs = means(masks)-baseline
    exceed = np.zeros(len(lags))
    for _ in range(runs):
        delta = means(rng.permutation(masks))-baseline
        exceed += np.abs(delta) >= np.abs(obs)-1e-12
    return adjust(pd.DataFrame(dict(lag=lags, teste="media_permutacao_B",
        referencia=baseline, efeito=obs, p_value=(exceed+1)/(runs+1))))


def analyze_repetitions(x, contests, windows, cfg):
    lags = range(1, min(len(x), cfg["repetition_max_lag"]+1))
    history, summaries, tests = [], [], []
    for lag in lags:
        r = repetitions(x,lag)
        history.append(pd.DataFrame(dict(concurso=np.asarray(contests)[lag:], lag=lag, repeticoes=r)))
        summaries.append(dict(lag=lag, **describe(r)))
        tests.append(dict(lag=lag, teste="hipergeometrica_A", referencia=LAW.mean(),
                          efeito=r.mean()-LAW.mean(), **goodness(r)))
    r = repetitions(x)
    counts = np.bincount(r, minlength=DRAW_SIZE+1)[SUPPORT]
    dist = pd.DataFrame(dict(repeticoes=SUPPORT, contagem=counts, frequencia=counts/len(r),
                             teorica=PMF, esperado=PMF*len(r)))
    by_window = [dict(janela=w, **describe(r[-(w-1):]))
                 for w in sorted(set(windows)|{len(x)}) if 1 < w <= len(x)]
    perm = temporal_tests(x,lags,cfg["repetition_permutations"],cfg["random_seed"])
    return dict(repetition_history=pd.concat(history,ignore_index=True),
        repetition_distribution=dist, repetition_statistics=pd.DataFrame([describe(r)]),
        repetition_by_window=pd.DataFrame(by_window), repetition_by_lag=pd.DataFrame(summaries),
        repetition_transition_matrix=transitions(r), repetition_conditional_probabilities=conditional(x),
        repetition_statistical_tests=pd.concat([adjust(pd.DataFrame(tests)),perm],ignore_index=True))
