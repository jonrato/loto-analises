"""Sobrevivência discreta e inferência condicional à composição dos concursos."""

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import norm

from .delays import EXPECTED_PROBABILITY as P, build_delay_matrix


def transition_counts(matrix, delays):
    """Linhas por dezena, colunas por atraso. A última linha temporal não tem alvo."""
    d = delays[:-1]
    width = int(d.max(initial=0)) + 1
    m = matrix.shape[1]
    # Um código extra absorve os atrasos desconhecidos.
    codes = np.where(d < 0, m * width, np.arange(m) * width + d)

    def count(weights=None):
        values = np.bincount(codes.ravel(), weights, minlength=m * width + 1)
        return values[:-1].reshape(m, width).astype(int)

    return count(), count(matrix[1:].ravel())


def survival_table(n, hits, rates, last):
    """S(k) = P(A >= k). Censura após c ausências informa A >= c."""
    rows = []
    starts = n[:, 0] + (last == 0)
    for i in range(len(rates) + 1):
        pooled = i == len(rates)
        risk = n.sum(axis=0) if pooled else n[i]
        events = hits.sum(axis=0) if pooled else hits[i]
        end = last if pooled else last[i:i+1]
        weights = starts if pooled else starts[i:i+1]
        if not weights.sum():
            continue
        s = 1.
        for k in range(np.count_nonzero(risk) + 1):
            r = risk[k] if k < len(risk) else 0
            h = events[k] if r else 0
            ref = np.average((1 - rates)**k, weights=weights) if pooled else (1-rates[i])**k
            rows.append((0 if pooled else i+1, k, r, h, (end == k).sum(),
                         s, (1-P)**k, ref))
            if r:
                s *= (r-h)/r
    return pd.DataFrame(rows, columns=[
        "dezena", "atraso", "em_risco", "eventos", "censuras_antes_do_teste",
        "sobrevivencia", "uniforme", "individual"])


def group_tail(n, hits, expected, minimum):
    """Funde a cauda até atingir o mínimo, inclusive na reamostragem."""
    tail = np.cumsum(n[:, ::-1], axis=1)[:, ::-1]
    cut = np.maximum(0, (tail >= minimum).sum(axis=1)-1)
    k = np.arange(n.shape[1])

    def merge(a):
        return np.where(k < cut[:, None], a,
                        np.where(k == cut[:, None],
                                 np.cumsum(a[:, ::-1], axis=1)[:, ::-1], 0))
    return merge(n), merge(hits), merge(expected), cut


def grouped_counts(n, hits, rates, minimum):
    expected = n * rates[:, None]
    return group_tail(*(np.vstack([a, a.sum(axis=0)]) for a in (n, hits, expected)), minimum)


def hazard_table(grouped, alpha):
    n, hits, expected, cut = grouped
    i, k = np.nonzero(n)
    size, success = n[i,k], hits[i,k]
    p = success / size
    z = norm.isf(alpha/2)
    center = (success + z*z/2)/(size + z*z)
    radius = z*np.sqrt(size*p*(1-p) + z*z/4)/(size + z*z)
    return pd.DataFrame(dict(
        dezena=(i+1) % len(n), atraso=k, cauda=k == cut[i],
        elegiveis=size, sucessos=success, fracassos=size-success,
        probabilidade=p, uniforme=P, individual=expected[i,k]/size,
        wilson_pontual_inf=np.maximum(0, center-radius),
        wilson_pontual_sup=np.minimum(1, center+radius)))


def scores(grouped):
    n, hits, expected, _ = grouped
    # Soma ponderada dos desvios quadráticos frente à frequência marginal.
    q = (((hits-expected)**2)/np.maximum(n, 1)).sum(axis=1)
    return np.r_[q[:-1].sum(), q[-1], q[:-1]]


def permutation_tests(matrix, grouped, settings):
    rates = matrix.mean(axis=0)
    obs = scores(grouped)
    b = settings["permutation_simulations"]
    rng = np.random.default_rng(settings["random_seed"])
    exceed = np.zeros(len(obs), dtype=int)
    for _ in range(b):
        shuffled = rng.permutation(matrix, axis=0)
        counts = transition_counts(shuffled, build_delay_matrix(shuffled))
        sim = scores(grouped_counts(*counts, rates, settings["min_observations"]))
        exceed += sim >= obs - 1e-12
    p = (exceed+1)/(b+1)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    n, _, _, cut = grouped
    sizes = np.r_[n[-1].sum(), n[-1].sum(), n[:-1].sum(axis=1)]
    testable = np.r_[np.any(cut[:-1]), cut[-1] > 0, cut[:-1] > 0].astype(bool)
    return pd.DataFrame(dict(
        teste=["global", "agregado"] + [f"dezena_{i:02}" for i in range(1,len(n))],
        elegiveis=sizes, estatistica=obs,
        rmse_pp=100*np.sqrt(obs/np.where(sizes, sizes, np.nan)),
        permutacoes=b, p_valor=np.where(testable,p,np.nan),
        p_holm=np.where(testable,adjusted,np.nan),
        significativo=testable & (adjusted <= settings["significance_level"])))


def compare_models(n, hits, rates):
    """Escores marginais por transição, sem hipótese de independência conjunta."""
    rows = []
    for name, p in [('uniforme', np.full_like(rates,P,dtype=float)), ('individual',rates)]:
        success = hits.sum(axis=1)
        size = n.sum(axis=1)
        failure = size-success
        loss = -xlogy(success,p)-xlogy(failure,1-p)
        brier = success*(1-p)**2+failure*p**2
        error = ((hits-n*p[:,None])**2 / np.maximum(n,1)).sum(axis=1)
        for i, count in enumerate(np.r_[size,size.sum()]):
            if count:
                ll, bs, mse = [(a[i] if i<len(size) else a.sum())/count
                               for a in (loss,brier,error)]
                rows.append(((i+1)%(len(size)+1), name, count, ll, bs, 100*np.sqrt(mse)))
    return pd.DataFrame(rows, columns=["dezena","modelo","elegiveis","log_loss","brier","rmse_hazard_pp"])


def analyze_delays(matrix, delays, settings):
    if (settings["min_observations"] < 1 or settings["permutation_simulations"] < 1
            or not 0 < settings["significance_level"] < 1):
        raise ValueError("Parâmetros inválidos para análise de atrasos")
    rates = matrix.mean(axis=0)
    n, hits = transition_counts(matrix, delays)
    grouped = grouped_counts(n, hits, rates, settings["min_observations"])
    hazard = hazard_table(grouped, settings["significance_level"])
    return dict(
        delay_survival=survival_table(n, hits, rates, delays[-1]),
        delay_hazard=hazard[hazard.dezena != 0],
        delay_hazard_aggregated=hazard[hazard.dezena == 0],
        delay_model_comparison=compare_models(n, hits, rates),
        delay_statistical_tests=permutation_tests(matrix, grouped, settings))


def write_summary(tables, settings, draws, path):
    tests = tables["delay_statistical_tests"]
    hazard = tables["delay_hazard_aggregated"]
    models = tables["delay_model_comparison"].query("dezena == 0")
    surv = tables["delay_survival"].query("dezena == 0")
    significant = tests.loc[tests.significativo, "teste"].tolist()
    conclusion = ("Há evidência de variação associada ao atraso em " + ", ".join(significant)
                  if significant else "Não foi detectada dependência significativa entre atraso e aparição seguinte após Holm")
    if tests.p_valor.isna().all():
        conclusion = "Faltaram faixas para testar a dependência"
    lines = [
        "# Bloco 4 — Análise de atrasos", "", "## Método", "",
        f"Foram analisados {draws} concursos e {hazard.elegiveis.sum()} transições elegíveis. "
        "O código 0 na coluna dezena representa o agregado. D[t] conta ausências desde a última "
        "aparição e só é comparado com X[t+1]. O prefixo desconhecido e o último alvo são excluídos.",
        "",
        f"Para o atraso completo A, S(k) = P(A ≥ k) é o produto de 1 − hazard(j) para j < k. "
        f"Há {surv.censuras_antes_do_teste.sum()} intervalos finais censurados. Após c ausências, "
        "eles contribuem até j = c−1. A referência uniforme é 0,4 elevado a k. "
        "A mistura das curvas individuais usa o número de intervalos iniciados por dezena. "
        "O hazard de referência individual usa frequências históricas ponderadas pelas exposições da faixa.",
        "",
        f"A ausência de memória implica hazard constante por dezena. A cauda é reunida até alcançar "
        f"{settings['min_observations']} observações ou esgotar a série. A estatística soma n vezes "
        "o quadrado do desvio em relação à referência individual por faixa. O teste global soma "
        "as estatísticas das dezenas. O agregado combina contagens antes de calcular desvios.",
        "",
        f"Foram usadas {settings['permutation_simulations']} permutações de concursos inteiros "
        f"(semente {settings['random_seed']}). Cada réplica refaz atrasos e faixas e preserva as "
        "marginais e coocorrências. O p unilateral inclui a observação original no numerador e "
        f"denominador. Holm controla a família de {len(tests)} testes com α = {settings['significance_level']}.",
        "", "## Resultados", "",
        "| Atraso | Elegíveis | Sucessos | Observado | Individual |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in hazard.itertuples():
        label = str(r.atraso) + ("+" if r.cauda else "")
        lines.append(f"| {label} | {r.elegiveis} | {r.sucessos} | {r.probabilidade:.2%} | {r.individual:.2%} |")
    lines.append("")
    for r in tests.head(2).itertuples():
        lines.append(f"- Teste {r.teste} com RMSE de {r.rmse_pp:.3f} pontos percentuais, "
                     f"p = {r.p_valor:.4f} e p Holm = {r.p_holm:.4f}.")
    for r in models.itertuples():
        lines.append(f"- Modelo {r.modelo} com log loss {r.log_loss:.7f}, Brier {r.brier:.7f} "
                     f"e RMSE por dezena e atraso sem agrupamento de {r.rmse_hazard_pp:.3f} pontos percentuais.")
    lines.extend(["", "## Limitações e conclusão", "",
        "Log loss e Brier menores indicam melhor ajuste marginal na própria amostra. "
        "As frequências usam todo o histórico e não houve validação preditiva fora da amostra. "
        "As permutações pressupõem ordem intercambiável e não testam uniformidade das marginais. "
        f"Os intervalos de Wilson de {1-settings['significance_level']:.0%} são pontuais e aproximados. "
        "Não incorporam dependência entre dezenas nem seleção da cauda e não fundamentam os testes. "
        "O agrupamento reduz a sensibilidade a efeitos raros.", "",
        conclusion + ". O resultado não prova independência nem justifica alterar pesos.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
