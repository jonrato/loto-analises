"""Orquestração. A otimização recebe somente o prefixo até a validação."""
from copy import deepcopy
from pathlib import Path
import json
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from .backtesting import (GROUPS, split, interval, prepare, strategy_specs, variants,
                          predict, trim_cache, fingerprint)
from .combination_engine import peak_mib
from .evaluation import evaluate, comparisons, summaries
from .optimizer import optimize, study_metadata, optimized_spec, list_studies


def periods(dates,opts):
    def describe(a,b):
        return dict(first=int(a+1),last=int(b),start=str(dates[a])[:10],end=str(dates[b-1])[:10])
    out = {k:describe(a,b) for k,(a,b) in split(len(dates),opts).items()}
    for name in ("validation","test"):
        try:
            r = interval(len(dates),opts,name)
            out[name+"_used"] = describe(r.start,r.stop)
        except ValueError:
            pass
    return out


def fit_study(matrix,dates,config,root,folds=None):
    b = config["backtesting"]
    targets = interval(len(matrix),b,"validation")
    prefix = matrix[:targets.stop]
    folds = folds or prepare(prefix,targets,config)
    ref = {"random_baseline":strategy_specs(config)["random_baseline"]}
    baseline,_ = evaluate(folds,ref,config,dates[:targets.stop],"validation",False)
    base = baseline.groupby("concurso").media.mean().to_dict()
    bounds = periods(dates,b)
    meta = study_metadata(config,prefix,targets,{k:v for k,v in bounds.items() if not k.startswith("test")})
    return optimize(config,prefix,folds,base,meta,root,dates[:targets.stop])


def compare_stage(folds,config,dates,stage,selected=None,matrix=None,only=None):
    b = config["backtesting"]
    registry = strategy_specs(config)
    names = list(dict.fromkeys(["random_baseline","filtered_random","original_weights",
                                *(only or b["strategies"] or registry.keys())]))
    specs = {n:registry[n] for n in names}
    separate = False
    if selected:
        chosen = selected["config"]
        spec = optimized_spec(chosen,selected["weights"])
        separate = bool(b["optimization"]["optional"])
        if not separate:
            specs["optimized"] = spec
    result,preds = evaluate(folds,specs,config,dates,stage)
    if separate:
        alt = prepare(matrix,[f.t for f in folds],chosen)
        rows,more = evaluate(alt,{"optimized":spec},chosen,dates,stage)
        result,preds = pd.concat([result,rows]),pd.concat([preds,more])
    return result,preds


def ablation(matrix,dates,config,folds):
    base = strategy_specs(config)
    specs = {n:s for n,s in base.items() if n.endswith("_only") or n=="original_weights"}
    specs.update(variants(config))
    specs["persistencia"] = base["original_weights"]
    frame,_ = evaluate(folds,specs,config,dates,"validation",False)
    changes = []
    for name in ["estrutural","sem_regularizacao","reversao","apenas_pares","pares_trios"]:
        alt = deepcopy(config)
        s = alt["scoring"]
        if name=="estrutural":
            alt["filters"]["limits"].update(alt["backtesting"]["ablation_filter"])
        if name=="sem_regularizacao":
            s["regularization"] = dict.fromkeys(s["regularization"],0)
        if name=="reversao":
            s["directions"]["weighted_recent"] = -1
        if name in ("apenas_pares","pares_trios"):
            s["internal_weights"]["correlation"] = {"pair_lift":1,"trio_lift":int(name=="pares_trios")}
        other = prepare(matrix,[f.t for f in folds],alt)
        changes.append(evaluate(other,{name:base["original_weights"]},alt,dates,"validation",False)[0])
    data = pd.concat([frame,*changes])
    result = comparisons(data,config["backtesting"],["original_weights"])
    result.loc[len(result)] = dict(fase="validation",estrategia="original_weights",baseline="original_weights",
        n=len(folds),media=frame.query("estrategia=='original_weights'").media.mean(),diferenca=0)
    return result


def sensitivity(folds,config,selected):
    base = np.array(list(selected["weights"].values()))
    k = config["backtesting"]["k"]
    rows = []
    for group in ["original",*GROUPS]:
        for delta in ([0.] if group=="original" else [-.02,.02]):
            w = base.copy()
            if delta:
                j = GROUPS.index(group)
                w[j] = max(0,w[j]+delta)
                w /= w.sum()
            spec = optimized_spec(selected["config"],w)
            means = []
            for f in folds:
                idx,_ = predict(f.candidates,spec,k,ranking=config["scoring"]["ranking"])
                means.append(f.hits[idx].mean())
            rows.append(dict(grupo=group,perturbacao=delta,media=np.mean(means),**dict(zip(GROUPS,w))))
    return pd.DataFrame(rows).assign(diferenca=lambda t:t.media-t.media.iloc[0])


def robustness(matrix,dates,config,selected):
    cfg = deepcopy(config)
    b = cfg["backtesting"]
    n = b["robustness_draws"]
    target = interval(len(matrix),b,"validation")
    opt = b["modes"][b["mode"]]
    k = b["k"]
    variations = {"referencia":{}, "outra_seed":{"random_seed":b["random_seed"]+1},
                  "janela_curta":{"window":"rolling","rolling_size":b["min_training"]},
                  "janela_longa":{"window":"rolling","rolling_size":2*b["min_training"]},
                  "metade_k":{"k":max(1,k//2)},"dobro_k":{"k":2*k},"amostra_menor":{}}
    a,end = split(len(matrix),b)["validation"]
    ranges = {}
    for year in sorted({str(d)[:4] for d in dates[a:end]}):
        label = "ano_"+year
        ranges[label] = [i for i in range(a,end) if str(dates[i])[:4]==year][-n:]
        variations[label] = {}
    results = []
    for label,extra in variations.items():
        alt = deepcopy(selected["config"])
        settings = alt["backtesting"]
        settings.update(extra)
        if label=="amostra_menor":
            settings["modes"][b["mode"]]["candidates"] = max(k, (opt["candidates"] or 100000)//2)
        ts = ranges.get(label,target[-n:])
        folds = prepare(matrix[:end],ts,alt)
        specs = {"optimized":optimized_spec(alt,selected["weights"]),
                 "random_baseline":strategy_specs(alt)["random_baseline"]}
        table,_ = evaluate(folds,specs,alt,dates,"validation",False)
        means = table.groupby("estrategia").media.mean()
        results.append(dict(cenario=label,inicio=ts[0]+1,fim=ts[-1]+1,k=settings["k"],
            seed=settings["random_seed"],candidatas=len(folds[0].hits),media=means.optimized,
            referencia=means.random_baseline,diferenca=means.optimized-means.random_baseline))
    return pd.DataFrame(results)


def benchmark_cost(matrix,config):
    """Tempo empírico por origem, extrapolado linearmente para conjuntos maiores."""
    b = config["backtesting"]
    t = interval(len(matrix),b,"validation")[-1]
    rows = []
    from .combinations import load_universe
    from .scoring import ScoringEngine
    universe = load_universe(**config["combinations"]["cache"])
    engine = ScoringEngine(config)
    start = perf_counter()
    engine.fit(matrix[:t],strategies=list(engine.registry))
    fit = perf_counter()-start
    for mode,options in b["modes"].items():
        size = options["candidates"] or len(universe)
        n = min(size,100000)
        masks = universe[np.random.default_rng(b["random_seed"]).choice(len(universe),n,replace=False)]
        start = perf_counter()
        data = []
        for batch in np.array_split(masks,max(1,int(np.ceil(n/32768)))):
            engine.pipeline.mask(batch)
            data.append(engine.transform(batch))
        feature = (perf_counter()-start)*size/n
        from .backtesting import Candidates
        pool = Candidates(masks,np.vstack([np.column_stack([v[g] for g in GROUPS]) for v in data]),
                          np.ones(n,bool),False,42)
        start = perf_counter()
        for _ in range(10):
            predict(pool,{"w":list(config["weights"].values())},b["k"])
        trial = (perf_counter()-start)*size/n/10
        count = sum(len(interval(len(matrix),dict(b,mode=mode),stage)) for stage in ["validation","test"])
        rows.append(dict(modo=mode,cortes=count,candidatas=size,ajuste_s=fit,features_s=feature,
            trial_por_corte_s=trial,estimativa_s=count*(fit+feature+trial*(20+options["trials"]/2)),
            cache_mib=count*size*34/2**20))
    return pd.DataFrame(rows)


def run_walk(block,matrix,dates,config,output,only=None,ablation_draws=None,study_root=None):
    tic = perf_counter()
    opts = config["backtesting"]
    mode = opts["mode"]
    root = output/"optimization"
    root.mkdir(parents=True,exist_ok=True)
    saved = root/mode
    saved.mkdir(exist_ok=True)
    if block=="studies":
        catalog = list_studies(root)
        print(catalog.to_string(index=False))
        catalog.to_csv(root/"studies.csv",index=False)
        return
    if (opts["k"]<1 or not opts["baseline_seeds"] or opts["bootstrap"]<1 or opts["block_length"]<1
            or opts["simulations"]<1 or opts["modes"][mode]["trials"]<1):
        raise ValueError("Parâmetros de avaliação inválidos")
    tables = {}
    def export(name,table):
        tables[name] = table
        for folder in (output,saved):
            table.to_csv(folder/(name+".csv"),index=False)
    if block in ("bt-benchmarks","9","all"):
        costs = benchmark_cost(matrix,config)
        print(costs.to_string(index=False),flush=True)
        export("backtesting_benchmarks",costs)
        if block=="bt-benchmarks":
            return
    if mode=="FULL" and opts["modes"]["FULL"]["trials"]>10 and block=="all":
        raise ValueError("Confira --block bt-benchmarks e invoque o estudo FULL explicitamente")
    full = block in ("9","all")
    dates = np.asarray(dates)
    bounds = periods(dates,opts)
    validation = interval(len(matrix),opts,"validation") if block!="final" else None
    selected = None
    if mode=="FULL" and opts["modes"]["FULL"]["trials"]>10 and block=="optimize":
        benchmark_config = deepcopy(config)
        benchmark_config["backtesting"].update(start=None,end=None)
        print(benchmark_cost(matrix,benchmark_config).to_string(index=False),flush=True)
    if validation:
        folds = prepare(matrix[:validation.stop],validation,config)
    if full or block=="optimize":
        selected,trials,imp = fit_study(matrix,dates,config,study_root or root,folds)
        export("optimization_trials",trials)
        export("optimization_parameter_importance",imp)
        export("optimization_best_parameters",pd.DataFrame([dict(study=selected["study"],
            trial=selected["trial"],objective=selected["objective"],**selected["weights"])]))
        for folder in (output,saved):
            (folder/"best_strategy.yaml").write_text(yaml.safe_dump(selected,sort_keys=False,allow_unicode=True))
    elif block in ("final","robustness"):
        candidates = []
        for path in root.glob("*.yaml"):
            record = yaml.safe_load(path.read_text())
            if record["metadata"]["study"]==opts["optimization"]["study"]+"-"+mode:
                # O intervalo de teste pode ser mais estreito sem mudar os parâmetros.
                check = deepcopy(config)
                if block=="final":
                    check["backtesting"]["start"] = record["config"]["backtesting"]["start"]
                    check["backtesting"]["end"] = record["config"]["backtesting"]["end"]
                target = range(record["metadata"]["validation_start"],record["metadata"]["validation_end"])
                if study_metadata(check,matrix,target,{})["config"]==record["metadata"]["config"]:
                    candidates.append(record)
        if len(candidates)!=1:
            raise ValueError("Especifique um estudo congelado compatível por --study, modo e configuração")
        selected = candidates[0]
        target = range(selected["metadata"]["validation_start"],selected["metadata"]["validation_end"])
        if (selected["metadata"]["history"]!=study_metadata(config,matrix,target,{})["history"]
                or selected["metadata"]["validation_end"]>split(len(matrix),opts)["test"][0]):
            raise ValueError("Corte ou histórico incompatível com a estratégia congelada")
        if selected["metadata"]["study"]!=opts["optimization"]["study"]+"-"+mode:
            raise ValueError("Estudo incompatível")
    results,predictions = [],[]
    if full or block in ("backtest","bt-compare","optimize"):
        rows,preds = compare_stage(folds,config,dates,"validation",selected,matrix[:validation.stop],only)
        results.append(rows)
        predictions.append(preds)
        if selected:
            export("optimization_validation_results",rows)
            chosen = selected["config"]
            optim_folds = folds if not opts["optimization"]["optional"] else prepare(matrix,validation,chosen)
            export("optimization_weight_sensitivity",sensitivity(optim_folds,chosen,selected))
    if full or block=="final":
        test = interval(len(matrix),opts,"test")
        if test.start<selected["metadata"]["validation_end"]:
            raise ValueError("Teste sobreposto à validação")
        test_folds = prepare(matrix,test,config)
        rows,preds = compare_stage(test_folds,config,dates,"test",selected,matrix,only)
        results.append(rows)
        predictions.append(preds)
        export("optimization_test_results",rows)
    if results:
        data = pd.concat(results,ignore_index=True)
        if not (data.corte<data.concurso).all():
            raise RuntimeError("Corte temporal inválido")
        export("backtesting_predictions",pd.concat(predictions,ignore_index=True))
        export("backtesting_results",data)
        summary,dist,annual = summaries(data)
        export("backtesting_strategy_summary",summary)
        export("backtesting_hits_distribution",dist)
        export("backtesting_annual_results",annual)
        export("backtesting_ranking_metrics",data[["fase","concurso","estrategia","seed","ranking",
            "filtrada","posicao","percentil","mrr","hit_rate_k","recall_k","top_1","top_5","top_10",
            "score_real","score_uniforme"]])
        tests = comparisons(data,opts)
        tests["metrica"] = "media"
        extra = []
        for metric in ("melhor","ge11","ge12"):
            comp = comparisons(data.assign(media=data[metric]),opts,["random_baseline"])
            comp["metrica"] = metric
            extra.append(comp)
        export("backtesting_statistical_tests",pd.concat([tests,*extra],ignore_index=True))
        export("backtesting_baseline_comparison",tests[["fase","estrategia","baseline","media","referencia","diferenca","relativa"]])
    if full or block=="ablation":
        export("backtesting_ablation_results",ablation(matrix[:validation.stop],dates,config,folds[-ablation_draws:] if ablation_draws else folds))
    if full or block=="robustness":
        export("strategy_robustness",robustness(matrix,dates,config,selected))
    trim_cache(Path(opts["cache"]["directory"]),opts["cache"]["max_mib"])
    from .walk_reports import present
    present(tables,bounds,opts,selected,perf_counter()-tic,saved,output/"reports" if study_root else None)
    print(f"{mode} em {perf_counter()-tic:.2f} s, pico {peak_mib():.1f} MiB")
