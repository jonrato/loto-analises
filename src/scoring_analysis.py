"""Execução em lotes com componentes compartilhados entre estratégias."""
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .combination_engine import peak_mib
from .combinations import (load_universe, batches, common_count, mask_to_combination,
                           uniform_sample)
from .scoring import ScoringEngine, rank_indices, diversify


def diagnostics(engine):
    features,params = [],[]
    values = {}
    for group,fields in engine.sample.items():
        for name,v in fields.items():
            norm = engine.normalizers[group,name]
            values[group+"."+name] = v
            x = v[np.isfinite(v)]
            features.append(dict(grupo=group,feature=name,n=len(v),validos=len(x),
                media=x.mean() if len(x) else np.nan,dp=x.std() if len(x) else np.nan,
                minimo=x.min() if len(x) else np.nan,maximo=x.max() if len(x) else np.nan,
                peso_interno=engine.internal[group][name],direcao=engine.cfg["directions"].get(name,1)))
            params.append(dict(grupo=group,feature=name,metodo=norm.method,minimo=norm.lo,
                maximo=norm.hi,media=norm.mean,dp=norm.std,mediana=norm.median,iqr=norm.iqr,
                constante=norm.constant,corte=engine.context.cutoff,id_contexto=engine.context.key))
    corr = pd.DataFrame(values).corr()
    redundant = [(a,b,corr.loc[a,b]) for a,b in combinations(corr,2) if abs(corr.loc[a,b])>=.85]
    if not features:
        return (pd.DataFrame(columns=["grupo","feature","n","validos","media","dp","minimo","maximo","peso_interno","direcao"]),
                pd.DataFrame(columns=["grupo","feature","metodo","minimo","maximo","media","dp","mediana","iqr","constante","corte","id_contexto"]),[])
    return pd.DataFrame(features),pd.DataFrame(params),redundant


def benchmark(engine,size):
    sample = uniform_sample(size,engine.seed)
    rows = []
    before = engine.extractor.seconds.copy()
    start = perf_counter()
    engine.transform(sample)
    elapsed = perf_counter()-start
    for g,t in engine.extractor.seconds.items():
        rows.append(("grupo",g,size,t-before[g]))
    rows.append(("lote","transform",size,elapsed))
    return rows


def shared_components(engine,masks,records):
    size = engine.cfg["batch_size"]
    before = engine.extractor.seconds.copy()
    start = perf_counter()
    data = {g:np.empty(len(masks)) for g in engine.internal}
    for i,m in enumerate(batches(masks,size)):
        fields = engine.transform(m,cache=True)
        for key,v in fields.items():
            data[key][i*size:i*size+len(m)] = v
    records.append(("execução","features",len(masks),perf_counter()-start))
    for g,t in engine.extractor.seconds.items():
        records.append(("grupo completo",g,len(masks),t-before[g]))
    return data


def top_percentiles(scores,idx,ascending):
    """Posto médio dos empates, incluindo os que cruzaram o corte top-K."""
    selected = scores[idx]
    values,inverse,n = np.unique(selected,return_inverse=True,return_counts=True)
    boundary = 0 if not ascending else -1
    n[boundary] = np.count_nonzero(scores==values[boundary])
    lower = n.cumsum()-n+(0 if ascending else len(scores)-n.sum())
    return (100*(lower+.5*n)/len(scores))[inverse]


def selection(engine,name,masks,scores,components):
    cfg = engine.cfg
    opts,div = cfg["ranking"],cfg["diversification"]
    k = opts["top_k"]
    if div["enabled"] and opts["ascending"]:
        raise ValueError("Diversificação requer ranking decrescente")
    pool = max(k,div["pool"]) if div["enabled"] else k
    idx = rank_indices(masks,scores,pool,opts["ascending"],opts["ties"],engine.seed)
    pct = top_percentiles(scores,idx,opts["ascending"])
    chosen = (diversify(masks[idx],scores[idx],div) if div["enabled"]
              else [(i,scores[j]) for i,j in enumerate(idx)])
    indices = idx[[i for i,_ in chosen]]
    selected = masks[indices]
    spec = engine.strategy_weights(name)
    raw = engine.extractor.transform(selected) if "random" not in spec else {}
    details,contributions = [],[]
    for order,(i,penalized) in enumerate(chosen):
        j = idx[i]
        mask = masks[j]
        key = dict(estrategia=name,posicao=i+1,bitmask=int(mask))
        fields = {f"{g}.{f}":float(v[order]) for g,d in raw.items()
                  if spec.get(g,0)>0 for f,v in d.items() if np.isfinite(v[order])}
        details.append(dict(**key,ordem_selecao=order+1,score=scores[j],score_penalizado=penalized,
            percentil=pct[i],dezenas=" ".join(f"{n:02}" for n in mask_to_combination(mask)),
            corte=engine.context.cutoff,features=json.dumps(fields)))
        for group,w in spec.items():
            value = scores[j] if group=="random" else components[group][j] if group in components else .5
            contributions.append(dict(**key,grupo=group,normalizado=value,peso=w,contribuicao=value*w))
    a,b = np.triu_indices(len(selected),1)
    shared = common_count(selected[a],selected[b])
    stats = dict(estrategia=name,selecionadas=len(selected),solicitadas=div["count"] if div["enabled"] else k,
        diversificacao=div["enabled"],media_comum=shared.mean() if len(shared) else np.nan,
        max_comum=shared.max() if len(shared) else np.nan,
        hamming_minimo=30-2*int(shared.max()) if len(shared) else np.nan)
    return details,contributions,stats,set(map(int,masks[idx[:k]]))


def run_scoring(block,history,config,output,strategy=None,universe=None):
    start = perf_counter()
    engine = ScoringEngine(config,strategy)
    cfg = engine.cfg
    full = block in ("8","all","compare")
    names = list(engine.registry) if full and not strategy else [engine.strategy]
    engine.fit(history,strategies=names)
    summary,norm,redundant = diagnostics(engine)
    tables = {"feature_summary":summary,"feature_normalization_report":norm}
    records = [("ajuste","contexto e calibração",len(history),perf_counter()-start)]
    if block in ("score-benchmarks","8","all"):
        for size in cfg["benchmarks"]["batch_sizes"]:
            records.extend(benchmark(engine,size))
    histograms = {}
    if block!="features":
        if universe is None:
            universe = load_universe(**config["combinations"]["cache"])
        size = cfg["batch_size"]
        t = perf_counter()
        if any(engine.filtered(name) for name in names):
            approved = np.concatenate([engine.pipeline.apply(m) for m in batches(universe,size)])
            if not len(approved):
                raise ValueError("Nenhum candidato aprovado pelos filtros")
        else:
            approved = universe
        records.append(("execução","filtragem",len(universe),perf_counter()-t))
        # Cada conjunto de candidatos ponderados usa seus próprios índices.
        summaries,details,contrib,diversities,sets = [],[],[],[],{}
        for filtered in (True,False):
            subset = [n for n in names if engine.filtered(n)==filtered]
            if not subset:
                continue
            masks = approved if filtered else universe
            needs = any("random" not in engine.strategy_weights(n) for n in subset)
            components = shared_components(engine,masks,records) if needs else {}
            for name in subset:
                t = perf_counter()
                scores = engine.combine(components,masks,name)
                scoring_time = perf_counter()-t
                if not np.isfinite(scores).all():
                    raise ValueError("Score inválido")
                if cfg["save_scores"]:
                    path = output/f"scores_{name}_{engine.context.key}.npy"
                    data = np.lib.format.open_memmap(path,mode="w+",shape=(len(scores),),
                                                    dtype=[("mask","u4"),("score","f8")])
                    data["mask"],data["score"] = masks,scores
                    data.flush()
                    del data
                histograms[name] = np.histogram(scores,bins=80,range=(0,1))[0]
                t = perf_counter()
                if block!="scoring":
                    rows,parts,div,selected = selection(engine,name,masks,scores,components)
                    details.extend(rows)
                    contrib.extend(parts)
                    diversities.append(div)
                    sets[name] = selected
                ranking_time = perf_counter()-t
                records.append(("estratégia",name,len(scores),scoring_time+ranking_time))
                summaries.append(dict(estrategia=name,candidatos=len(scores),
                    filtros=json.dumps(engine.pipeline.settings if filtered else {}),
                    corte=engine.context.cutoff,media=scores.mean(),dp=scores.std(),
                    empates_maximo=int((scores==scores.max()).sum()),
                    minimo=scores.min(),maximo=scores.max(),mediana=np.median(scores),
                    scoring_s=scoring_time,ranking_explicacao_s=ranking_time))
        tables["scoring_strategy_summary"] = pd.DataFrame(summaries)
        if details:
            tables["scoring_top_combinations"] = pd.DataFrame(details)
            tables["scoring_feature_contributions"] = pd.DataFrame(contrib)
            tables["scoring_diversity_report"] = pd.DataFrame(diversities)
            tables["scoring_strategy_comparison"] = pd.DataFrame([
                dict(a=a,b=b,comuns=len(x&y),jaccard=len(x&y)/len(x|y))
                for a,x in sets.items() for b,y in sets.items()])
    times = pd.DataFrame(records,columns=["etapa","nome","quantidade","segundos"])
    times["pico_processo_mib"] = peak_mib()
    times["cache_hits"] = engine.context.cache_hits
    tables["scoring_benchmarks"] = times
    for name,table in tables.items():
        table.to_csv(output/(name+".csv"),index=False)
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    if histograms:
        from .visualizations import plot_scoring
        plot_scoring(tables,histograms,engine.strategy,reports)
    elapsed = perf_counter()-start
    write_summary(tables,engine,redundant,elapsed,reports/"scoring_engine_summary.md")
    print(f"Bloco de scoring em {elapsed:.3f} s | pico {peak_mib():.1f} MiB | cache {engine.context.cache_hits}")
    return tables


def write_summary(tables,engine,redundant,elapsed,path):
    cfg = engine.cfg
    lines = ["# Índices experimentais da Lotofácil", "",
        f"Ajuste até o concurso {engine.context.cutoff}. Estratégia de referência `{engine.strategy}`. "
        "Os índices ordenam candidatas. Não estimam chance de acerto e não estabelecem uma estratégia vencedora.",
        "", "## Método", "",
        f"A normalização {cfg['normalization']['method']} usa uma amostra uniforme comum de "
        f"{cfg['normalization']['sample_size']} máscaras com semente {engine.seed}. Os resumos de features "
        "descrevem essa amostra. Componentes ausentes e constantes valem 0,5. A média interna "
        "ponderada de cada grupo precede a soma ponderada. A referência marginal soma log-odds "
        "regularizadas, sem hipótese de independência entre dezenas.",
        "", "A frequência recente pondera janelas disponíveis, truncadas ao passado. Atrasos usam "
        "o último estado conhecido e transições com alvo observado no prefixo. A raridade geométrica "
        "não implica aumento do hazard. Repetições e padrões usam razões entre massas empíricas "
        "suavizadas e teóricas. Pares e trios usam médias de lifts corrigidos e regularizados. "
        "As direções e intensidades são hipóteses configuráveis.",
        "", "## Redundância", ""]
    lines += [f"- {a} e {b} com r = {r:.4f}" for a,b,r in redundant] or ["Nenhum par atingiu |r| ≥ 0,85."]
    if "scoring_strategy_summary" in tables:
        lines += ["","## Resultados descritivos","",
                  "| Estratégia | Candidatas | Média | DP | Máximo | Score e ranking (s) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in tables["scoring_strategy_summary"].itertuples():
            lines.append(f"| {r.estrategia} | {r.candidatos} | {r.media:.6f} | {r.dp:.6f} | "
                         f"{r.maximo:.6f} | {r.scoring_s+r.ranking_explicacao_s:.4f} |")
        lines += ["",f"Filtros disponíveis no corte: `{json.dumps(engine.pipeline.settings)}`. "
                  "O CSV registra os filtros por estratégia. A referência aleatória pura ignora os filtros."]
    if "scoring_top_combinations" in tables:
        top = tables["scoring_top_combinations"]
        r = top[top.estrategia==engine.strategy].iloc[0]
        lines += ["",f"Primeira seleção da referência com índice {r.score:.8f} e dezenas {r.dezenas}. "
                  "O percentil usa posto médio dos empates. A sobreposição considera o ranking anterior "
                  "à diversificação. A seleção gulosa pode retornar menos combinações que o pedido. "
                  "Diversificar altera a cobertura conjunta, sem aumentar a probabilidade individual."]
        tied = tables["scoring_strategy_summary"].query("empates_maximo > 1")
        if len(tied):
            lines += ["",f"Empates no máximo, com desempate {cfg['ranking']['ties']}", ""]
            lines += [f"- {r.estrategia} com {r.empates_maximo} candidatas" for r in tied.itertuples()]
        comp = tables["scoring_strategy_comparison"]
        lines += ["",f"Interseções com a referência no top {cfg['ranking']['top_k']}", ""]
        lines += [f"- {r.b} com {r.comuns} em comum" for r in comp[comp.a==engine.strategy].itertuples() if r.b!=engine.strategy]
    lines += ["","## Desempenho e limites","",
        f"Execução local em {elapsed:.3f} s, pico residente de {peak_mib():.1f} MiB. "
        f"Leituras de cache estático validadas por SHA-256 — {engine.context.cache_hits}. "
        "Os tempos por estratégia excluem a extração compartilhada e incluem a explicação das selecionadas. "
        "O CSV de benchmarks separa ajuste, lotes e execução. Não houve validação fora da amostra, "
        "otimização de pesos nem estimativa de retorno financeiro.",""]
    path.write_text("\n".join(lines),encoding="utf8")
