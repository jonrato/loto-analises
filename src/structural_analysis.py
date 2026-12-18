"""Comparações estruturais sob concursos uniformes independentes."""
from math import comb

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chisquare

from .association_tests import adjust
from .distributions import (BITS, JOINT, SIZES, UNIVERSE, N, K, exact_references,
                            extract_features, fit_references)

QUANTILES = [1,5,10,25,50,75,90,95,99]
FILES = {
    "parity_distribution": ("pares","impares"), "sum_distribution": ("soma",),
    "row_distribution": ("linha",), "column_distribution": ("coluna",),
    "border_center_distribution": ("moldura","miolo"),
    "diagonal_distribution": ("diagonal_",),
    "adjacency_distribution": ("adj_","componentes"),
    "consecutive_sequences": ("sequencias","maior_sequencia","menor_sequencia","isoladas","consecutivos"),
    "number_gaps_distribution": ("intervalo","maior_intervalo","media_intervalos","variancia_intervalos")
}


def method(name):
    if name in JOINT:
        return "hipergeométrica multivariada"
    if name in SIZES:
        return "hipergeométrica"
    if name=="soma":
        return "programação dinâmica"
    if name=="intervalo":
        return "combinatória"
    return "enumeração exata"


def compare_distribution(name, fitted, minimum=5):
    """Agrupa categorias adjacentes usando apenas as contagens esperadas."""
    if minimum<5:
        raise ValueError("Mínimo esperado deve ser pelo menos 5")
    d = fitted.copy()
    obs = d.contagem.to_numpy()
    n = obs.sum()
    q = d.teorica.to_numpy()
    expected = n*q
    variance = expected*(1-q)
    starts = [0]
    accumulated = 0.
    for i,v in enumerate(expected):
        accumulated += v
        if accumulated>=minimum:
            starts.append(i+1)
            accumulated = 0.
    if len(starts)>1:
        starts.pop()
    stat = p = np.nan
    if name=="intervalo":
        # Variância da contagem agregada, com covariância dos 14 intervalos.
        joint = np.array([comb(max(0,N-2*int(g)),K-2)/UNIVERSE for g in d.index])
        variance += n*(K-2)*(joint-q*q)
        starts = [0]
    elif len(starts)>1:
        stat,p = chisquare(np.add.reduceat(obs,starts),np.add.reduceat(expected,starts))
    d["esperado"] = expected
    d["residuo"] = (obs-expected)/np.sqrt(variance)
    d["grupo_teste"] = np.searchsorted(starts,np.arange(len(obs)),side="right")
    d["acumulada"] = d.empirica.cumsum()
    d["acumulada_teorica"] = d.teorica.cumsum()
    d["padrao"] = name
    d["metodo"] = method(name)
    d["categoria"] = (d.index.astype(str).str.zfill(5) if name in JOINT else d.index)
    stats = dict(padrao=name,metodo=method(name),n=n,
                 tv=np.abs(obs-expected).sum()/(2*n),
                 js_bits=jensenshannon(obs/n,q,base=2)**2,
                 chi2=stat,gl=len(starts)-1,cohen_w=np.sqrt(stat/n),p_value=p)
    return d.reset_index(drop=True),stats


def summarize(history, name, reference):
    v = history[name]
    result = dict(padrao=name,n=len(v),media=v.mean(),mediana=v.median(),moda=v.mode().min(),
                  variancia=v.var(ddof=0),desvio_padrao=v.std(ddof=0),minimo=v.min(),maximo=v.max())
    result.update({f"p{q:02}":s for q,s in zip(QUANTILES,np.percentile(v,QUANTILES))})
    result["media_teorica"] = mu = reference.index.to_numpy()@reference.to_numpy()
    result["variancia_teorica"] = ((reference.index.to_numpy()-mu)**2)@reference.to_numpy()
    return result


def analyze_structures(matrix, contests, windows, cfg):
    batch = cfg["batch_size"]
    groups = cfg["groups"]
    history = extract_features(matrix.astype(np.uint32)@BITS,bitmask=True,
                               groups=groups,batch_size=batch)
    history.insert(0,"concurso",np.asarray(contests))
    laws = exact_references(groups,batch)
    fitted = fit_references(history,laws)
    outputs = {key:[] for key in FILES}
    outputs["complementary_patterns"] = []
    summaries,tests,refs = [],[],[]
    for name,table in fitted.items():
        d,test = compare_distribution(name,table,cfg["min_expected"])
        tests.append(test)
        refs.append(d[["padrao","categoria","teorica","metodo"]])
        key = next((k for k,prefix in FILES.items() if name.startswith(prefix)), "complementary_patterns")
        if key=="parity_distribution":
            d["janela"] = len(history)
            d["pares"] = d.categoria if name=="pares" else K-d.categoria
            d["impares"] = K-d.pares
        outputs[key].append(d)
        if name not in (*JOINT,"intervalo"):
            summaries.append(summarize(history,name,laws[name]))
    for w in sorted(set(windows)):
        if w<=0 or w>=len(history):
            continue
        history[f"media_movel_soma_{w}"] = history.soma.rolling(w).mean()
        parity = fit_references(history.tail(w),{k:laws[k] for k in ("pares","impares")})
        for name,table in parity.items():
            d,_ = compare_distribution(name,table,cfg["min_expected"])
            d["janela"] = w
            d["pares"] = d.categoria if name=="pares" else K-d.categoria
            d["impares"] = K-d.pares
            outputs["parity_distribution"].append(d)
    tests = adjust(pd.DataFrame(tests))
    tests["significativo"] = tests.p_holm<=cfg["significance_level"]
    tables = {key:pd.concat(items,ignore_index=True) if items else pd.DataFrame(columns=outputs["sum_distribution"][0].columns)
              for key,items in outputs.items()}
    tables.update(structural_features_history=history,
                  structural_theoretical_distributions=pd.concat(refs,ignore_index=True),
                  structural_statistical_tests=tests,structural_feature_summary=pd.DataFrame(summaries))
    return tables


def write_structural_report(tables,cfg,path):
    summary = tables["structural_feature_summary"].set_index("padrao")
    tests = tables["structural_statistical_tests"].set_index("padrao")
    sig = tests[tests.significativo]
    h = tables["structural_features_history"]
    lines = [
        "# Estrutura das combinações da Lotofácil", "",
        f"Analisamos {len(h)} concursos até o concurso {h.concurso.iloc[-1]} e as {UNIVERSE} "
        "combinações equiprováveis de 15 entre 25. As referências são exatas.", "",
        "## Método", "",
        "Para contagens em conjuntos fixos usamos a hipergeométrica e para ocupações conjuntas sua versão multivariada. A soma foi calculada "
        "por programação dinâmica sobre cardinalidade e soma parcial. Para uma distância g "
        "entre dezenas ordenadas, a massa é C(25−g,14)/C(25,15). Os outros padrões foram "
        f"enumerados em lotes de até {cfg['batch_size']} combinações. O CSV teórico identifica cada método.",
        "",
        "Cada código de ocupação conjunta tem cinco dígitos em ordem, incluindo zeros iniciais. "
        "O centro usa coordenadas de 1 a 5 e a dispersão é a média das distâncias quadráticas "
        "ao centro. Componentes usam quatro vizinhos. Pares diagonais incluem ambas as direções. "
        "Sequências incluem isoladas e atravessam a mudança de linha. Fibonacci inclui o 1 uma vez.",
        "",
        f"Pearson testa uma categoria por concurso sob sorteios independentes. Agrupamos categorias "
        f"vizinhas na ordem do suporte até expectativa mínima de {cfg['min_expected']}, unindo a sobra ao último grupo. "
        "Os resíduos usam variância binomial antes do agrupamento. Para os 14 intervalos dependentes "
        "por concurso incorporamos a covariância entre duas lacunas na variância das contagens. "
        "O histograma agregado de intervalos e as janelas sobrepostas são descritivos.",
        "",
        f"Holm controla a família de {tests.p_value.count()} testes com α = {cfg['significance_level']}. "
        "BH é exploratório devido à dependência dos padrões. TV e Jensen–Shannon em bits usam o suporte "
        "completo. O w de Cohen usa as classes agrupadas. Variâncias são populacionais e a moda "
        "em caso de empate é a menor categoria.", "",
        "## Comparações selecionadas", "",
        "| Medida | Média observada | Média uniforme | TV | JS (bits) | w | p | Holm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    names = ["pares","soma","moldura","miolo","diagonal_principal","diagonal_secundaria",
             "componentes","sequencias","maior_sequencia","media_intervalos",*sig.index]
    for name in dict.fromkeys(names):
        r = tests.loc[name]
        means = "— | —" if name in JOINT else f"{summary.loc[name,'media']:.4f} | {summary.loc[name,'media_teorica']:.4f}"
        lines.append(f"| {name} | {means} | {r.tv:.5f} | {r.js_bits:.6f} | {r.cohen_w:.4f} | "
                     f"{r.p_value:.6g} | {r.p_holm:.6g} |")
    s = summary.loc["soma"]
    lines.extend(["",f"A soma variou de {s.minimo:g} a {s.maximo:g}, com mediana {s.mediana:g}, "
                  f"moda {s.moda:g} e variância {s.variancia:.4f} frente a 325.", "",
                  f"## Resultados após Holm ({len(sig)} rejeições)", ""])
    for name,r in sig.iterrows():
        lines.append(f"- {name} com w = {r.cohen_w:.4f} e p ajustado = {r.p_holm:.6g}.")
    if {"coluna_5","final_0"}.issubset(sig.index):
        lines.extend(["","O final 0 reúne 10 e 20, ambas na quinta coluna (5, 10, 15, 20 e 25). "
                      "Esses resultados se sobrepõem e podem refletir diferenças marginais entre dezenas."])
    lines.extend(["","Os demais testes não rejeitaram a referência uniforme após Holm. Isso não prova "
                  "uniformidade. As leis são exatas, mas os p-valores de Pearson são assintóticos. "
                  "A TV tende a crescer em suportes grandes e esparsos, como as ocupações conjuntas.",
                  "", "## Uso futuro", "",
                  "A extração aceita lotes ou máscaras uint32. O ajuste por prefixo fornece massas históricas "
                  "e teóricas, razão entre elas, raridade em bits e desvios das médias por padrão. "
                  "Uma categoria frequente contém mais combinações e não aumenta a probabilidade individual "
                  "sob uniformidade. Não somamos probabilidades dependentes. Propriedades aritméticas e "
                  "espaciais são exploratórias. Backtesting temporal futuro poderá avaliar a estabilidade "
                  "das razões e seu ganho fora da amostra com ajuste restrito ao passado.", ""])
    path.write_text("\n".join(lines),encoding="utf8")
