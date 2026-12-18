"""Associações contemporâneas e cruzadas, com referências distintas."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .association_tests import adjust, ratio
from .statistics import DRAW_SIZE, TOTAL_NUMBERS, EXPECTED_PROBABILITY

PAIRS, TRIOS = [np.array(list(combinations(range(TOTAL_NUMBERS), k))).T for k in (2, 3)]


def joint_probability(k):
    j = np.arange(k)
    return np.prod((DRAW_SIZE-j)/(TOTAL_NUMBERS-j))


def cross_stats(x, lag):
    """Linhas A no passado, colunas B no futuro, margens do recorte alinhado."""
    if not 0 < lag < len(x):
        raise ValueError("Lag inválido")
    x = np.asarray(x, dtype=float)
    a, b = x[:-lag], x[lag:]
    n = len(a)
    left = a.sum(0)[:, None]
    right = b.sum(0)
    joint = a.T @ b
    scale = np.sqrt(left*(n-left) * (right*(n-right)))
    return left, right, joint, ratio(n*joint-left*right, scale)


def temporal(x, cfg):
    lags = cfg["temporal_lags"]
    if len(set(lags)) != len(lags) or not lags:
        raise ValueError("Lags vazios ou duplicados")
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(cfg["random_seed"])
    i, j = np.where(~np.eye(x.shape[1], dtype=bool))
    frames = []
    for lag in lags:
        left, right, joint, phi = cross_stats(x, lag)
        n = len(x)-lag
        cond = ratio(joint, left)[i,j]
        frames.append(pd.DataFrame(dict(lag=lag, a=i+1, b=j+1, n=n,
            elegiveis=left[i,0].astype(int), sucessos=joint[i,j].astype(int),
            p_b_dado_a=cond, marginal_b=right[j]/n, diferenca=cond-right[j]/n,
            phi=phi[i,j])))
    result = pd.concat(frames, ignore_index=True)
    observed = np.abs(result.phi.to_numpy()).reshape(len(lags), -1)
    exceed = np.zeros_like(observed)
    runs = cfg["temporal_permutations"]
    for _ in range(runs):
        y = rng.permutation(x)
        for row, lag in enumerate(lags):
            phi = cross_stats(y, lag)[3][i,j]
            # Para séries degeneradas, conte réplicas indefinidas conservadoramente.
            exceed[row] += ~np.isfinite(phi) | (np.abs(phi) >= observed[row]-1e-14)
    result["p_value"] = np.where(result.phi.isna(), np.nan, (1+exceed.ravel())/(runs+1))
    return adjust(result)


def counts(x):
    x = np.asarray(x, dtype=float)
    a, b = PAIRS
    i, j, k = TRIOS
    pair = x.T @ x
    # Produtos de duas colunas em lotes, seguidos de uma multiplicação BLAS.
    triples = np.zeros((len(a), x.shape[1]))
    for start in range(0, len(x), 1024):
        batch = x[start:start+1024]
        triples += (batch[:,a] * batch[:,b]).T @ batch
    index = np.zeros_like(pair, dtype=int)
    index[a,b] = np.arange(len(a))
    return pair, triples[index[i,j], k]


def contemporary(x):
    n = len(x)
    pair, trio = counts(x)
    marginal = pair.diagonal()/n
    tables = []
    for ids, values in [(PAIRS, pair[tuple(PAIRS)]), (TRIOS, trio)]:
        k = len(ids)
        ref = joint_probability(k)
        freq = values/n
        lift = ratio(freq, marginal[ids].prod(0))
        unique, inverse = np.unique(values, return_inverse=True)
        pv = np.array([binomtest(int(v), n, ref).pvalue for v in unique])[inverse]
        table = pd.DataFrame(dict(zip("abc", ids+1)))
        table = table.assign(contagem=values.astype(int), frequencia=freq,
            prob_esperada=ref, esperado=n*ref, desvio=values-n*ref,
            desvio_absoluto=np.abs(values-n*ref), desvio_relativo=freq/ref-1,
            lift=lift, lift_corrigido=lift*EXPECTED_PROBABILITY**k/ref,
            residuo=(values-n*ref)/np.sqrt(n*ref*(1-ref)), p_value=pv)
        for pos in range(k):
            rest = np.delete(ids, pos, axis=0)
            name = "abc"[pos] + "_dado_" + "".join(c for c in "abc"[:k] if c != "abc"[pos])
            denominator = marginal[rest[0]] if k == 2 else pair[tuple(rest)]/n
            table["p_"+name] = ratio(freq, denominator)
        if k == 2:
            ma, mb = marginal[ids]
            table["phi"] = ratio(freq-ma*mb, np.sqrt(ma*(1-ma)*mb*(1-mb)))
        table["rank_positivo"] = table.desvio.rank(method="min", ascending=False).astype(int)
        table["rank_negativo"] = table.desvio.rank(method="min").astype(int)
        tables.append(adjust(table))
    return tables


def switch_round(x, rng):
    """Uma troca 2×2 por par disjunto de linhas, com propostas simétricas."""
    a, b = rng.permutation(len(x))[:len(x)//2*2].reshape(2,-1)
    delta = x[a].astype(int)-x[b]
    u = rng.random(delta.shape)
    i = (u*(delta > 0)).argmax(1)
    j = (u*(delta < 0)).argmax(1)
    valid = (delta.max(1)>0) & (delta.min(1)<0)
    a, b, i, j = (v[valid] for v in (a,b,i,j))
    x[a,i], x[b,j], x[a,j], x[b,i] = 0, 0, 1, 1


def simulate(x, cfg):
    rng = np.random.default_rng(cfg["random_seed"])
    y = x.copy()
    rows, cols = x.sum(1), x.sum(0)
    for model in ("A", "B"):
        for step in range(cfg["uniform_simulations" if model == "A" else "margin_simulations"]):
            if model == "A":
                keys = rng.random(x.shape)
                y_uniform = keys <= np.partition(keys, DRAW_SIZE-1, axis=1)[:, DRAW_SIZE-1,None]
                sample = y_uniform
            else:
                for _ in range(cfg["burn_in"] if step == 0 else cfg["thinning"]):
                    switch_round(y, rng)
                if not (np.array_equal(rows,y.sum(1)) and np.array_equal(cols,y.sum(0))):
                    raise ValueError("Margens alteradas")
                sample = y
            pair, triple = counts(sample)
            yield model, (pair[tuple(PAIRS)], triple)


def global_tests(x, tables, cfg):
    """Energia dos resíduos e máximo absoluto sob A e B, em fluxo."""
    observed = []
    for t in tables:
        observed.extend([t.residuo.pow(2).mean(), t.residuo.abs().max()])
    samples = {"A": [], "B": []}
    for model, vectors in simulate(x, cfg):
        stats = []
        for k, v in enumerate(vectors, 2):
            p = joint_probability(k)
            z = (v-len(x)*p)/np.sqrt(len(x)*p*(1-p))
            stats.extend([np.mean(z*z), np.abs(z).max()])
        samples[model].append(stats)
    frames = []
    for model, sims in samples.items():
        values = np.array(sims)
        table = pd.DataFrame(dict(modelo=model, familia=["pares"]*2+["trios"]*2,
            teste=["media_z2","max_abs_z"]*2, observado=observed,
            media_simulada=values.mean(0), simulacoes=len(values),
            autocorr_sim_lag1=[pd.Series(v).autocorr() if len(v)>2 and np.ptp(v) else np.nan
                               for v in values.T],
            p_value=(1+(values >= np.array(observed)-1e-10).sum(0))/(1+len(values))))
        frames.append(adjust(table))
    return pd.concat(frames, ignore_index=True)


def analyze_correlations(x, cfg):
    pairs, triples = contemporary(x)
    return dict(pair_correlations=pairs, trio_correlations=triples,
                temporal_cross_correlations=temporal(x, cfg),
                correlation_statistical_tests=global_tests(x, (pairs, triples), cfg))
