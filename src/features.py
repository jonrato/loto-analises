"""Features descritivas. As combinações de entrada usam dezenas de 1 a 25."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .correlations import PAIRS, TRIOS, counts, joint_probability
from .association_tests import ratio
from .repetitions import repetitions
from .statistics import DRAW_SIZE, TOTAL_NUMBERS, EXPECTED_PROBABILITY

POSITIONS = {k: np.array(list(combinations(range(DRAW_SIZE),k))).T for k in (2,3)}


@dataclass(frozen=True)
class AssociationFeatures:
    last: np.ndarray
    distribution: np.ndarray
    pairs: np.ndarray
    triples: np.ndarray
    temporal_sum: np.ndarray
    temporal_n: np.ndarray


def fit_associations(matrix, stop=None, lag=1):
    """Ajuste no prefixo [0, stop). O alvo é a linha stop, nunca incluída."""
    if stop is not None and not 1 < stop <= len(matrix):
        raise ValueError("Corte inválido")
    x = np.asarray(matrix[:stop], dtype=float)
    if not 0 < lag < len(x):
        raise ValueError("Histórico insuficiente")
    dist = np.bincount(repetitions(x), minlength=DRAW_SIZE+1)/(len(x)-1)
    pair, triple = counts(x)
    marginal = x.mean(0)
    lookups = []
    for ids, values in [(PAIRS, pair[tuple(PAIRS)]), (TRIOS, triple)]:
        k = len(ids)
        lookup = np.full((TOTAL_NUMBERS,)*k, np.nan)
        lift = ratio(values/len(x), marginal[ids].prod(0))
        lookup[tuple(ids)] = lift * EXPECTED_PROBABILITY**k / joint_probability(k)
        lookups.append(lookup)
    a, b = x[:-lag], x[lag:]
    delta = ratio(a.T@b, a.sum(0)[:,None])-b.mean(0)
    np.fill_diagonal(delta, np.nan)
    active = delta[x[-lag]==1]
    return AssociationFeatures(x[-1].astype(int), dist, *lookups,
                               np.nansum(active,0), np.isfinite(active).sum(0))


def candidate_features(candidates, fitted, batch_size=4096):
    """Uma linha por candidata. Médias de lift e diferença temporal sem pesos."""
    raw = np.asarray(candidates)
    if (raw.ndim != 2 or raw.shape[1]!=DRAW_SIZE or batch_size < 1
            or not np.issubdtype(raw.dtype,np.integer)):
        raise ValueError("Esperada matriz inteira de combinações")
    result = np.empty((len(raw),5))
    for start in range(0,len(raw),batch_size):
        rows = np.sort(raw[start:start+batch_size].astype(int),axis=1)-1
        if (rows<0).any() or (rows>=TOTAL_NUMBERS).any() or (np.diff(rows)==0).any():
            raise ValueError("Dezenas inválidas")
        out = result[start:start+len(rows)]
        r = fitted.last[rows].sum(1)
        out[:,0] = r
        out[:,1] = fitted.distribution[r]
        for k, lookup in [(2,fitted.pairs),(3,fitted.triples)]:
            out[:,k] = lookup[tuple(rows[:,idx] for idx in POSITIONS[k])].mean(1)
        out[:,4] = ratio(fitted.temporal_sum[rows].sum(1), fitted.temporal_n[rows].sum(1))
    return dict(zip(("repeticoes","frequencia_repeticoes","lift_pares",
                     "lift_trios","diferenca_temporal"),result.T))


# Bloco 8. O contexto é descartado ao mudar o corte. Apenas categorias
# estruturais e leis combinatórias são reutilizáveis entre históricos.
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import pandas as pd

from .combinations import (binary_to_masks, masks_to_binary, common_count,
                           validate_masks, _checksum)
from .delay_inference import transition_counts
from .delays import build_delay_matrix
from .distributions import _extract, exact_references, fit_references
from .repetitions import conditional, PMF, SUPPORT

VERSION = "features-1"
GROUPS = ("historical_frequency","recent_frequency","relative_delay",
          "repetition","correlation","distribution")
STRUCTURE = dict(parity=["pares"],sum=["soma"],rows=["linhas_conjuntas"],
    columns=["colunas_conjuntas"],border=["moldura"],sequences=["sequencias","maior_sequencia","isoladas"],
    adjacency=["adj_horizontal","adj_vertical","adj_diagonal","componentes"],
    gaps=["maior_intervalo","media_intervalos","variancia_intervalos"],
    ranges=["baixas","amplitude"],arithmetic=["primos","fibonacci","multiplos_3"],
    digits=[f"final_{i}" for i in range(10)],spatial=["centro_linha","centro_coluna","dispersao"])


def cached_arrays(options,key,build):
    """NPZ sem pickle, vinculado à versão e ao conteúdo das entradas estáticas."""
    if not options["enabled"]:
        return build(),False
    root = Path(options["directory"])
    root.mkdir(parents=True,exist_ok=True)
    name = hashlib.sha256(VERSION.encode()+key).hexdigest()
    path = root/(name+".npz")
    checksum = root/(name+".sha256")
    try:
        if checksum.read_text()==_checksum(path):
            with np.load(path,allow_pickle=False) as f:
                return dict(f),True
    except (OSError,ValueError,BadZipFile,EOFError):
        pass
    values = build()
    np.savez(path,**values)
    checksum.write_text(_checksum(path))
    return values,False


def _association_lookup(ids,weights):
    """Divide monômios de ordem 2/3 em metades de 12 e 13 bits.

    Termos cruzados têm pelo menos um lado unitário. A tabela do outro
    lado acumula os coeficientes por essa dezena, sem expandir 455 trios.
    """
    parts = []
    for offset,width in [(0,12),(12,13)]:
        other = 25-width
        bits = (np.arange(1<<width)[:,None]>>np.arange(width))&1
        local = (ids>=offset)&(ids<offset+width)
        size = local.sum(0)
        own = size==len(ids)
        terms = ids[:,own]-offset
        inside = np.ones((len(bits),own.sum()),dtype=bool)
        for row in terms:
            inside &= bits[:,row].astype(bool)
        base = inside@weights[own]
        cross = (size==len(ids)-1) & ((len(ids)==3) | (offset==0))
        table = np.zeros((len(bits),other))
        if cross.any():
            cols = ids[:,cross]
            single = cols[-1]-12 if offset==0 else cols[0]
            multi = (cols[:-1] if offset==0 else cols[1:])-offset
            coeff = np.zeros((width**len(multi),other))
            pos = np.ravel_multi_index(tuple(multi),(width,)*len(multi))
            coeff[pos,single] = weights[cross]
            products = bits if len(multi)==1 else (bits[:,:,None]*bits[:,None,:]).reshape(len(bits),-1)
            table = products@coeff
        parts.append((base,table,bits))
    def aggregate(masks):
        lo,hi = masks&4095,masks>>12
        value = parts[0][0][lo]+parts[1][0][hi]
        value += (parts[0][1][lo]*parts[1][2][hi]).sum(1)
        if len(ids)==3:
            value += (parts[1][1][hi]*parts[0][2][lo]).sum(1)
        return value/(105 if len(ids)==2 else 455)
    return aggregate


class FeatureContext:
    def __init__(self,config,history,stop=None):
        self.cfg = config["scoring"]
        self.groups = config["structural"]["groups"]
        if stop is not None and not 2<=stop<=len(history):
            raise ValueError("Corte inválido")
        x = np.asarray(history[:stop]).copy()
        self.masks = binary_to_masks(x)
        self.cutoff = n = len(x)
        if n<2:
            raise ValueError("Forneça ao menos dois concursos")
        self.key = hashlib.sha256(VERSION.encode()+self.masks.tobytes()+
                                  json.dumps(config,sort_keys=True).encode()).hexdigest()
        self.x = x.astype(float)
        self.reg = reg = self.cfg["regularization"]
        if not all(np.isfinite(v) and v>=0 for v in reg.values()):
            raise ValueError("Regularização inválida")
        p = x.mean(0)
        f = EXPECTED_PROBABILITY
        sm = (n*p+reg["marginal"]*f)/(n+reg["marginal"])
        safe = sm.clip(1e-12,1-1e-12)
        self.numbers = dict(absolute=x.sum(0),frequency=p,deviation=p-f,
            historical_z=(p-f)*np.sqrt(n/(f*(1-f))),regularized=sm,
            log_odds=np.log(safe/(1-safe)))
        windows = config["analysis"]["frequency_windows"]
        w = np.asarray(self.cfg["window_weights"],float)
        if len(w)!=len(windows) or not np.isfinite(w).all() or w.min()<0 or w.sum()<=0:
            raise ValueError("Pesos de janelas inválidos")
        recent = []
        for window in windows:
            size = min(n,window)
            rate = x[-size:].mean(0)
            recent.append(rate)
            self.numbers[f"rate_{window}"] = rate
            self.numbers[f"recent_z_{window}"] = (rate-f)*np.sqrt(size/.24)
            self.numbers[f"delta_{window}"] = rate-p
        self.numbers.update(weighted_recent=np.average(recent,axis=0,weights=w),
            trend=recent[0]-recent[-1],ema=pd.DataFrame(x).ewm(
                span=self.cfg["ema_span"],adjust=False).mean().iloc[-1].to_numpy())
        self.lookups = {}
        self.repeats = {}
        self.laws = {}
        self.cache_hits = 0

    def delays(self):
        delays = build_delay_matrix(self.x)
        d = delays[-1].astype(float)
        n,h = transition_counts(self.x,delays)
        p = self.numbers["frequency"]
        a = self.reg["conditional"]
        known = (d>=0)&(d<n.shape[1])
        risk,hits = [np.where(known,v[np.arange(25),d.astype(int).clip(0,v.shape[1]-1)],0)
                     for v in (n,h)]
        hazard = np.where(risk>0,(hits+a*p)/np.maximum(risk+a,1),p)
        d[d<0] = np.nan
        survival = .4**d
        self.numbers.update(delay=d,relative=d/(2/3),delay_z=(d-2/3)/np.sqrt(.4/.36),
            survival=survival,rarity=-np.log2(survival),hazard=hazard,
            empirical_hazard=ratio(hits,risk),hazard_delta=hazard-p)

    def repetition(self):
        c = conditional(self.x).iloc[:-1]
        self.numbers.update(after_hit=c.p_presente.to_numpy(),after_miss=c.p_ausente.to_numpy())
        a = self.reg["repetition"]
        for lag in self.cfg["repetition_lags"]:
            if lag<1:
                raise ValueError("Lag inválido")
            if lag>=self.cutoff:
                self.repeats[lag] = None
                continue
            r = repetitions(self.x,lag)
            counts_lag = np.bincount(r,minlength=16)[SUPPORT]
            expected = len(r)*PMF
            self.repeats[lag] = (counts_lag/len(r), (counts_lag+a*PMF)/(expected+a*PMF),
                                 (counts_lag-expected)/np.sqrt(expected*(1-PMF)))

    def associations(self,keys):
        x = self.x
        shrink = len(x)/(len(x)+self.reg["association"])
        if "temporal" in keys:
            a,b = x[:-1],x[1:]
            delta = ratio(a.T@b,a.sum(0)[:,None])-b.mean(0)
            np.fill_diagonal(delta,np.nan)
            active = delta[x[-1]==1]
            self.temporal = np.nansum(active,0)*shrink,np.isfinite(active).sum(0)
        if not set(keys)-{"temporal"}:
            return
        pair,trio = counts(x) if any(k.startswith("trio") for k in keys) else (x.T@x,None)
        p = self.numbers["frequency"]
        for label,ids,values in [("pair",PAIRS,pair[tuple(PAIRS)]),("trio",TRIOS,trio)]:
            if values is None:
                continue
            ref = joint_probability(len(ids))
            rate = values/len(x)
            joint = p[ids].prod(0)
            lift = ratio(rate,joint)*.6**len(ids)/ref
            features = {"count":values,"frequency":rate,"lift":1+shrink*(lift-1),
                        "raw_lift":lift,"residual":(values-len(x)*ref)/np.sqrt(len(x)*ref*(1-ref))}
            if label=="pair":
                features["phi"] = ratio(rate-joint,np.sqrt((p[ids]*(1-p[ids])).prod(0)))
            for suffix,v in features.items():
                key = label+"_"+suffix
                if key in keys:
                    self.lookups[key] = _association_lookup(ids,np.nan_to_num(v,nan=1. if "lift" in key else 0.))

    def structures(self,keys):
        names = [s for k in keys for s in STRUCTURE[k]]
        def build():
            laws = exact_references(self.groups)
            return {k:np.vstack((v.index,v.values)) for k,v in laws.items()}
        arrays,hit = cached_arrays(self.cfg["cache"],json.dumps(self.groups,sort_keys=True).encode(),build)
        self.cache_hits += hit
        laws = {name:pd.Series(arrays[name][1],index=arrays[name][0]) for name in names}
        history = pd.DataFrame(_extract(self.masks,self.groups)[0])
        fitted = fit_references(history,laws)
        a = self.reg["structural"]
        for name,t in fitted.items():
            self.laws[name] = (t.index.to_numpy(),((t.contagem+a*t.teorica)/
                                ((self.cutoff+a)*t.teorica)).to_numpy())


class FeatureExtractor:
    def __init__(self,context,requested):
        self.ctx = context
        self.requested = requested
        self.seconds = {k:0. for k in requested}
        for group,keys in requested.items():
            if group=="relative_delay":
                context.delays()
            elif group=="repetition":
                context.repetition()
            elif group=="correlation":
                context.associations(keys)
            elif group=="distribution":
                context.structures(keys)

    def _categories(self,masks,cache):
        c = self.ctx
        def build():
            data,_ = _extract(masks,c.groups)
            return {name:np.searchsorted(support,data[name]).astype(np.uint16)
                    for name,(support,_) in c.laws.items()}
        if not cache:
            return build()
        key = json.dumps(list(c.laws)).encode()+masks.tobytes()
        result,hit = cached_arrays(c.cfg["cache"],key,build)
        c.cache_hits += hit
        return result

    def transform(self,candidates,cache=False):
        m = validate_masks(candidates)
        c = self.ctx
        result = {}
        indices = None
        for group,keys in self.requested.items():
            start = perf_counter()
            fields = {}
            if group=="distribution":
                categories = self._categories(m,cache)
                for key in keys:
                    fields[key] = np.mean([c.laws[k][1][categories[k]] for k in STRUCTURE[key]],axis=0)
            for key in keys:
                if key in fields:
                    continue
                if key in c.lookups:
                    fields[key] = c.lookups[key](m)
                elif key=="temporal":
                    x = masks_to_binary(m)
                    fields[key] = ratio(x@c.temporal[0],x@c.temporal[1])
                elif key.startswith("repeat_"):
                    prefix,lag = key.rsplit("_",1)
                    lag = int(lag)
                    if c.repeats[lag] is None:
                        fields[key] = np.full(len(m),np.nan)
                    else:
                        r = common_count(m,c.masks[-lag]).astype(int)
                        emp,rat,z = c.repeats[lag]
                        fields[key] = {"repeat_count":r,"repeat_empirical":emp[r-5],
                            "repeat_theory":PMF[r-5],"repeat_ratio":rat[r-5],
                            "repeat_residual":z[r-5]}[prefix]
                else:
                    if indices is None:
                        indices = np.nonzero(masks_to_binary(m))[1].reshape(-1,15)
                    name,_,agg = key.partition("__")
                    values = c.numbers[name][indices]
                    if name=="log_odds":
                        agg = "sum"
                    if agg not in ("","mean","sum","min","max","std"):
                        raise ValueError(f"Agregação desconhecida: {agg}")
                    fields[key] = getattr(np,agg or "mean")(values,axis=1)
            result[group] = fields
            self.seconds[group] += perf_counter()-start
        return result
