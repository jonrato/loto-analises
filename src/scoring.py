"""Índices experimentais. Scores não representam probabilidades de sorteio."""
from copy import deepcopy

import numpy as np
from scipy.special import expit

from .combinations import batches, common_count, uniform_sample, validate_masks
from .features import GROUPS, FeatureContext, FeatureExtractor
from .filters import fit_pipeline


class FeatureNormalizer:
    def __init__(self,method="minmax",clip_quantile=0.):
        if method not in ("minmax","zscore","percentile","robust","logistic") or not 0<=clip_quantile<.5:
            raise ValueError("Normalização inválida")
        self.method,self.q = method,clip_quantile

    def fit(self,values):
        x = np.asarray(values,dtype=float)
        x = np.clip(x[np.isfinite(x)],-1e150,1e150)
        if not len(x):
            x = np.zeros(1)
        self.lo,self.hi = np.quantile(x,[self.q,1-self.q])
        x = np.clip(x,self.lo,self.hi)
        self.mean,self.std = x.mean(),x.std()
        a,self.median,b = np.quantile(x,[.25,.5,.75])
        self.iqr = b-a
        self.constant = np.isclose(self.hi,self.lo,rtol=1e-13,atol=1e-15)
        if self.method=="percentile":
            self.sorted = np.sort(x)
        return self

    def transform(self,values):
        a = np.asarray(values,dtype=float)
        if self.constant:
            return np.full(a.shape,.5)
        x = np.clip(a,self.lo,self.hi) if self.q else np.clip(a,-1e150,1e150)
        if self.method=="minmax":
            v = (x-self.lo)/(self.hi-self.lo)
        elif self.method=="percentile":
            v = (np.searchsorted(self.sorted,x)+np.searchsorted(self.sorted,x,side="right"))/(2*len(self.sorted))
        elif self.method=="robust":
            v = .5+(x-self.median)/(4*(self.iqr or self.std))
        else:
            z = (x-self.mean)/self.std
            v = expit(z) if self.method=="logistic" else .5+z/6
        return np.where(np.isfinite(a),np.clip(v,0,1),.5)


def weights(values):
    if isinstance(values,dict):
        if set(values)!=set(GROUPS):
            raise ValueError("Informe os seis grupos")
        values = [values[k] for k in GROUPS]
    w = np.asarray(values,dtype=float)
    if w.shape!=(6,) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1,rtol=0,atol=1e-10):
        raise ValueError("Pesos inválidos")
    return w


def random_keys(masks,seed):
    """Prioridades pseudoaleatórias SplitMix64 independentes da partição em lotes."""
    x = np.asarray(masks,dtype=np.uint64)+np.uint64(seed)*np.array([0x9E3779B97F4A7C15],dtype=np.uint64)
    x = (x^(x>>30))*np.uint64(0xBF58476D1CE4E5B9)
    x = (x^(x>>27))*np.uint64(0x94D049BB133111EB)
    return ((x^(x>>31))>>11).astype(float)/2**53


def rank_indices(masks,scores,k=None,ascending=False,ties="deterministic",seed=42):
    s = np.asarray(scores,float)
    m = np.asarray(masks)
    if len(s)!=len(m) or not np.isfinite(s).all() or ties not in ("deterministic","random"):
        raise ValueError("Ranking inválido")
    n = len(s)
    if k is None:
        k = n
    if k<1 or n==0:
        raise ValueError("Ranking vazio")
    key = s if ascending else -s
    if k<n:
        boundary = np.partition(key,k-1)[k-1]
        better = np.flatnonzero(key<boundary)
        tied = np.flatnonzero(key==boundary)
        missing = k-len(better)
        if len(tied)>missing:
            secondary = m[tied] if ties=="deterministic" else random_keys(m[tied],seed)
            tied = tied[np.argpartition(secondary,missing-1)[:missing]]
        idx = np.r_[better,tied]
    else:
        idx = np.arange(n)
    secondary = m[idx] if ties=="deterministic" else random_keys(m[idx],seed)
    return idx[np.lexsort((secondary,key[idx]))]


def diversify(masks,scores,options):
    """Guloso no pool ordenado. Diversidade mínima = menor Hamming/20."""
    count = options["count"]
    shared = np.zeros(len(masks),int)
    allowed = np.ones(len(masks),bool)
    chosen = []
    if (count<1 or not 0<=options["min_diversity"]<=1 or options["penalty"]<0
            or not 0<=options["max_shared"]<=15 or not 0<=options["min_hamming"]<=20):
        raise ValueError("Diversificação inválida")
    for _ in range(count):
        if not allowed.any():
            break
        penalty = options["penalty"]*shared/15
        utility = scores-penalty
        i = int(np.argmax(np.where(allowed,utility,-np.inf)))
        chosen.append((i,float(utility[i])))
        shared = np.maximum(shared,common_count(masks,masks[i]))
        allowed[i] = False
        allowed &= (shared<=options["max_shared"]) & (30-2*shared>=max(
            options["min_hamming"],20*options["min_diversity"]))
    return chosen


class ScoringEngine:
    def __init__(self,config,strategy=None):
        self.config = deepcopy(config)
        self.cfg = self.config["scoring"]
        self.strategy = strategy or self.cfg["strategy"]
        self.registry = self.cfg["strategies"]
        self.seed = self.cfg["seed"]

    def strategy_weights(self,name):
        spec = self.registry[name]
        kind = spec.get("kind","weighted")
        if kind in ("random","log_odds"):
            return {kind:1.}
        if kind!="weighted":
            raise ValueError(f"Tipo de estratégia desconhecido: {kind}")
        w = spec["weights"]
        return dict(zip(GROUPS,weights(self.config["weights"] if w=="original" else w)))

    def filtered(self,name):
        return self.registry[name].get("filtered",True)

    def fit(self,history,stop=None,strategies=None):
        self.context = c = FeatureContext(self.config,history,stop)
        names = strategies or [self.strategy]
        unknown = set(names)-self.registry.keys()
        if unknown:
            raise ValueError(f"Estratégias desconhecidas: {sorted(unknown)}")
        filters = self.config["filters"] if any(self.filtered(n) for n in names) else {"exclude_previous_draws":False}
        self.pipeline = fit_pipeline(c.masks,filters)
        needed = {g for name in names for g,w in self.strategy_weights(name).items() if w>0}
        self.internal = {}
        for g in GROUPS:
            if g not in needed:
                continue
            raw = self.cfg["internal_weights"][g]
            if not all(np.isfinite(v) and v>=0 for v in raw.values()):
                raise ValueError("Pesos internos inválidos")
            active = {k:v for k,v in raw.items() if v and self.cfg["enabled"][g]
                      and (g!="distribution" or c.groups.get(k,True))}
            self.internal[g] = {k:v/sum(active.values()) for k,v in active.items()}
        if "log_odds" in needed:
            self.internal["log_odds"] = {"log_odds":1.}
        if any(d not in (-1,0,1) for d in self.cfg["directions"].values()):
            raise ValueError("Direções permitidas: -1, 0, 1")
        self.extractor = FeatureExtractor(c,{k:list(v) for k,v in self.internal.items() if v})
        opts = self.cfg["normalization"].copy()
        sample = uniform_sample(opts.pop("sample_size"),self.seed)
        if not len(sample):
            raise ValueError("Amostra vazia")
        self.sample = self.extractor.transform(sample)
        self.normalizers = {(g,k):FeatureNormalizer(**opts).fit(v)
                            for g,fields in self.sample.items() for k,v in fields.items()}
        self.last = None
        return self

    def components(self,fields,n):
        out = {}
        for group,inner in self.internal.items():
            values = np.zeros(n) if inner else np.full(n,.5)
            for key,w in inner.items():
                norm = self.normalizers[group,key].transform(fields[group][key])
                direction = self.cfg["directions"].get(key,1)
                values += w*(.5+direction*(norm-.5))
            out[group] = values
        return out

    def transform(self,candidates,cache=False):
        masks = validate_masks(candidates)
        return self.components(self.extractor.transform(masks,cache),len(masks))

    def combine(self,components,masks,name=None):
        spec = self.strategy_weights(name or self.strategy)
        if "random" in spec:
            return random_keys(masks,self.seed)
        return sum(w*components[g] for g,w in spec.items() if w)

    def score(self,candidates):
        masks = validate_masks(candidates)
        return np.concatenate([self.combine(self.transform(m),m)
                               for m in batches(masks,self.cfg["batch_size"])])

    def rank(self,candidates,k=None):
        m = validate_masks(candidates)
        if self.filtered(self.strategy):
            m = np.concatenate([self.pipeline.apply(x) for x in batches(m,self.cfg["batch_size"])])
        if not len(m):
            raise ValueError("Nenhum candidato aprovado")
        self.last = m,self.score(m)
        return self.top_k(k)

    def top_k(self,k=None):
        if self.last is None:
            raise ValueError("Execute rank antes de top_k")
        m,s = self.last
        opts = self.cfg["ranking"]
        idx = rank_indices(m,s,k,opts["ascending"],opts["ties"],self.seed)
        return m[idx],s[idx]

    def explain(self,combination):
        from .combinations import mask_to_combination
        m = validate_masks(combination)
        if len(m)!=1:
            raise ValueError("Informe uma máscara")
        fields = self.extractor.transform(m)
        components = self.components(fields,1)
        if "random" in self.strategy_weights(self.strategy):
            components["random"] = random_keys(m,self.seed)
        values = {g:float(x[0]) for g,x in components.items()}
        spec = self.strategy_weights(self.strategy)
        contrib = {g:w*values.get(g,.5) for g,w in spec.items()}
        result = dict(mask=int(m[0]),numbers=mask_to_combination(m[0]).tolist(),
                      strategy=self.strategy,cutoff=self.context.cutoff,score=sum(contrib.values()),
                      components=values,weights=spec,contributions=contrib,
                      raw={k:float(v[0]) for f in fields.values() for k,v in f.items()})
        if self.last is not None:
            masks,scores = self.last
            where = np.flatnonzero(masks==m[0])
            if len(where):
                result.update(position=position(masks,scores,where[0],self.cfg),
                              percentile=percentile(scores,result["score"]))
        return result


def percentile(scores,value):
    return 100*((scores<value).sum()+.5*(scores==value).sum())/len(scores)


def position(masks,scores,index,cfg):
    value = scores[index]
    options = cfg["ranking"]
    better = scores<value if options["ascending"] else scores>value
    same = masks[scores==value]
    candidate = masks[index]
    if options["ties"]=="random":
        same = random_keys(same,cfg["seed"])
        candidate = random_keys([candidate],cfg["seed"])[0]
    return int(1+better.sum()+(same<candidate).sum())
