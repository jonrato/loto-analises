"""Avaliação após a seleção. Inferência pareada na unidade concurso."""
import numpy as np
import pandas as pd

from .association_tests import adjust
from .backtesting import predict
from .combinations import common_count, uniform_sample
from .repetitions import SUPPORT,PMF
from .scoring import random_keys


def diagnostic(fold,spec,seed,scores,idx,ranking):
    c = fold.candidates
    filtered = spec.get("filtered",True)
    eligible = fold.passed or not filtered
    ref = scores[c.approved] if filtered else scores
    if spec.get("random"):
        value = random_keys([fold.truth],seed+c.seed)[0]
    else:
        w = np.asarray(spec["w"],float)
        value = np.einsum("i,i->",fold.diagnostic[:len(w)],w)
    asc = ranking.get("ascending",False)
    better = int((ref<value if asc else ref>value).sum())
    tied = int((ref==value).sum())
    exact = c.full and eligible
    if exact:
        same = c.masks[scores==value] if not filtered else c.masks[(scores==value)&c.approved]
        prior = same<fold.truth
        if ranking["ties"]=="random":
            prior = random_keys(same,c.seed)<random_keys([fold.truth],c.seed)[0]
        pos = better+int(prior.sum())+1
        fraction = (pos-.5)/len(ref)
    else:
        pos = np.nan
        fraction = (better+.5*tied)/len(ref) if eligible else 1.
    hit = int((c.masks[idx]==fold.truth).any())
    return dict(filtrada=not eligible,ranking="exato" if c.full else "amostral",
        posicao=pos,percentil=100*(1-fraction),score_real=value,score_uniforme=scores.mean(),
        mrr=1/pos if exact else (0. if c.full else np.nan),hit_rate_k=hit,recall_k=hit,
        top_1=int(fraction<=.01),top_5=int(fraction<=.05),top_10=int(fraction<=.10))


def metrics(hits):
    h = np.asarray(hits)
    return dict(media=h.mean(),mediana=np.median(h),variancia=h.var(),dp=h.std(),
        melhor=h.max(),pior=h.min(),**{f"n{i}":int((h==i).sum()) for i in SUPPORT},
        **{f"ge{i}":int(h.max()>=i) for i in range(11,16)})


def evaluate(folds,specs,config,dates,stage,save=True):
    opts = config["backtesting"]
    k = opts["k"]
    ranking = config["scoring"]["ranking"]
    rows,predictions = [],[]
    for fold in folds:
        c = fold.candidates
        null = uniform_sample(opts["simulations"],c.seed+100000)
        for name,spec in specs.items():
            seeds = opts["baseline_seeds"] if spec.get("random") else [0]
            for seed in seeds:
                idx,scores = predict(c,spec,k,seed,ranking)
                h = fold.hits[idx]
                selected = c.masks[idx]
                info = dict(fase=stage,concurso=fold.t+1,data=str(dates[fold.t])[:10],
                    estrategia=name,seed=seed,k=k)
                sim = common_count(null[:,None],selected).max(axis=1)
                rows.append(dict(**info,inicio=fold.start+1,corte=fold.end,
                    candidatas=len(c.masks),filtros=fold.settings if spec.get("filtered",True) else "{}",
                    **metrics(h),**diagnostic(fold,spec,seed,scores,idx,ranking),
                    melhor_nulo=sim.mean(),ge11_nulo=(sim>=11).mean(),ge12_nulo=(sim>=12).mean()))
                if save:
                    predictions.append(pd.DataFrame(dict(**info,ordem=np.arange(1,k+1),
                        bitmask=selected,score=scores[idx],acertos=h)))
    return pd.DataFrame(rows),pd.concat(predictions,ignore_index=True) if predictions else None


def paired(differences,opts):
    """Bootstrap circular e trocas pareadas de sinal em blocos contíguos."""
    x = np.asarray(differences,float)
    n = len(x)
    b = min(opts["block_length"],max(1,n//3))
    reps = opts["bootstrap"]
    rng = np.random.default_rng(opts["random_seed"])
    count = (n+b-1)//b
    chunks = np.add.reduceat(x,np.arange(0,n,b))
    boot,extreme = [],0
    for i in range(0,reps,256):
        shape = (min(256,reps-i),count)
        starts = rng.integers(0,n,shape)
        idx = (starts[:,:,None]+np.arange(b)).reshape(shape[0],-1)[:,:n]%n
        boot.extend(x[idx].mean(1))
        signs = rng.choice([-1,1],size=shape)
        extreme += (np.abs(signs@chunks)>=abs(x.sum())-1e-12).sum()
    lo,hi = np.quantile(boot,[.025,.975])
    return dict(n=n,bloco=b,diferenca=x.mean(),ic_inf=lo,ic_sup=hi,
                efeito=x.mean()/x.std(ddof=1) if n>1 and x.std()>0 else 0.,
                lag1=pd.Series(x).autocorr() if n>2 and x[:-1].std()>0 and x[1:].std()>0 else np.nan,
                p_value=(extreme+1)/(reps+1))


def comparisons(frame,opts,baselines=("random_baseline","filtered_random","theory")):
    parts = []
    for stage,d in frame.groupby("fase"):
        wide = d.pivot_table(index="concurso",columns="estrategia",values="media")
        rows = []
        for baseline in baselines:
            ref = pd.Series(9.,index=wide.index) if baseline=="theory" else wide[baseline]
            for name in wide:
                if name==baseline:
                    continue
                diff = wide[name]-ref
                if diff.isna().any():
                    raise ValueError("Concursos desalinhados")
                rows.append(dict(fase=stage,estrategia=name,baseline=baseline,
                    media=wide[name].mean(),referencia=ref.mean(),relativa=diff.mean()/ref.mean() if ref.mean() else np.nan,
                    **paired(diff,opts)))
        parts.append(adjust(pd.DataFrame(rows)))
    return pd.concat(parts,ignore_index=True)


def summaries(frame):
    grouping = ["fase","estrategia"]
    # A variabilidade entre sementes é descrita separadamente.
    stats = frame.groupby(grouping+["concurso"]).mean(numeric_only=True).reset_index()
    agg = stats.groupby(grouping).mean(numeric_only=True).drop(columns=["concurso","seed"])
    agg["concursos"] = stats.groupby(grouping).size()
    agg["dp_seeds"] = frame.groupby(grouping+["seed"]).media.mean().groupby(level=[0,1]).std(ddof=0)
    dist = []
    for (stage,name),df in frame.groupby(grouping):
        counts = df[[f"n{i}" for i in SUPPORT]].sum().to_numpy()
        probs = counts/counts.sum()
        mean = probs@SUPPORT
        var = probs@((SUPPORT-mean)**2)
        agg.loc[(stage,name),"variancia_jogos"] = var
        agg.loc[(stage,name),"dp_jogos"] = np.sqrt(var)
        mid = np.searchsorted(counts.cumsum(),[(counts.sum()+1)//2,(counts.sum()+2)//2])
        agg.loc[(stage,name),"mediana_jogos"] = SUPPORT[mid].mean()
        for i,p,theory in zip(SUPPORT,probs,PMF):
            values = df[f"n{i}"]
            dist.append(dict(fase=stage,estrategia=name,acertos=i,contagem=values.sum(),
                frequencia=p,teorica=theory,media_por_concurso=values.mean(),
                concursos_com_faixa=(values>0).mean()))
    annual = frame.assign(ano=frame.data.str[:4]).groupby(grouping+["ano"]).agg(
        concursos=("concurso","nunique"),media=("media","mean"),melhor=("melhor","mean"),
        ge11=("ge11","mean"),ge12=("ge12","mean")).reset_index()
    return agg.reset_index(),pd.DataFrame(dist),annual
