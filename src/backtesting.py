"""Origens cronológicas e cache. Os rótulos ficam fora da interface de seleção."""
from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path
import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from .combinations import binary_to_masks, common_count, load_universe, _checksum
from .features import GROUPS, VERSION
from .scoring import ScoringEngine, weights, rank_indices, diversify, random_keys
from .filters import fit_pipeline

ALGORITHM = VERSION+"-walk-1"
COLUMNS = (*GROUPS,"log_odds")


def fingerprint(obj):
    return sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()


def split(n,opts):
    ratios = [opts[k+"_ratio"] for k in ("train","validation","test")]
    if min(ratios)<=0 or not np.isclose(sum(ratios),1):
        raise ValueError("Divisão temporal inválida")
    a,b = int(n*ratios[0]),int(n*sum(ratios[:2]))
    if not 0<a<b<n:
        raise ValueError("Amostra insuficiente")
    return dict(train=(0,a),validation=(a,b),test=(b,n))


def interval(n,opts,stage):
    a,b = split(n,opts)[stage]
    a = max(a,opts["min_training"],(opts.get("start") or 1)-1)
    b = min(b,opts.get("end") or n)
    limit = opts["modes"][opts["mode"]]["draws"]
    if limit:
        a = max(a,b-limit)
    if b<=a:
        raise ValueError(f"Sem concursos elegíveis em {stage}")
    return range(a,b)


def origins(targets,opts):
    if opts["window"] not in ("expanding","rolling") or opts["refit_every"]<1:
        raise ValueError("Janela inválida")
    for i,t in enumerate(targets):
        end = t-i%opts["refit_every"]
        start = 0 if opts["window"]=="expanding" else max(0,end-opts["rolling_size"])
        if end-start<opts["min_training"]:
            raise ValueError("Treino insuficiente")
        yield t,start,end


@dataclass
class Candidates:
    masks: np.ndarray
    components: np.ndarray
    approved: np.ndarray
    full: bool
    seed: int


@dataclass
class Evaluation:
    t: int
    start: int
    end: int
    candidates: Candidates
    truth: int
    hits: np.ndarray
    diagnostic: np.ndarray
    passed: bool
    settings: str


def cache_key(prefix,config,t,start,end,masks):
    return fingerprint([ALGORITHM,t,start,end,sha256(prefix.tobytes()).hexdigest(),
        config["scoring"],config["analysis"],config["structural"],config["filters"],
        config["backtesting"]["random_seed"],sha256(masks.tobytes()).hexdigest()])


def trim_cache(root,limit_mib):
    """Limpa somente entradas próprias completas entre execuções."""
    files = sorted(root.glob("fold-*.npy"),key=lambda p:p.stat().st_mtime,reverse=True)
    size = 0
    for path in files:
        size += path.stat().st_size
        if size>limit_mib*2**20:
            path.unlink()
            for suffix in [".json",".labels.npz"]:
                path.with_suffix(suffix).unlink(missing_ok=True)


def prepare(matrix,targets,config,universe=None):
    cfg = config["backtesting"]
    options = cfg["modes"][cfg["mode"]]
    size = options["candidates"]
    if universe is None:
        universe = load_universe(**config["combinations"]["cache"])
    if not 0<cfg["k"]<=(size or len(universe))<=len(universe):
        raise ValueError("K ou tamanho de amostra inválido")
    root = Path(cfg["cache"]["directory"])
    root.mkdir(exist_ok=True,parents=True)
    required = len(targets)*(size or len(universe))*34
    if required>cfg["cache"]["max_mib"]*2**20:
        raise ValueError(f"Cache requer pelo menos {required/2**20:.0f} MiB. Aumente max_mib ou reduza o intervalo.")
    result = []
    reused = 0
    tic = perf_counter()
    model = None
    for t,start,end in origins(targets,cfg):
        seed = cfg["random_seed"]+t
        rng = np.random.default_rng(seed)
        masks = universe if not size else universe[rng.choice(len(universe),size,replace=False)]
        prefix = matrix[start:end]
        key = cache_key(prefix,config,t,start,end,masks)
        path = root/f"fold-{key}.npy"
        meta = path.with_suffix(".json")
        labels = path.with_suffix(".labels.npz")
        target = binary_to_masks(matrix[t:t+1])[0]
        dtype = np.dtype([("mask","u4"),("ok","?"),("x","f4",(len(COLUMNS),))])
        try:
            info = json.loads(meta.read_text())
            if (info["key"]!=key or info["sha"]!=_checksum(path)
                    or info["labels"]!=_checksum(labels)):
                raise ValueError
            block = np.load(path,mmap_mode="r",allow_pickle=False)
            if block.dtype!=dtype or block.shape!=(len(masks),):
                raise ValueError
            with np.load(labels,allow_pickle=False) as y:
                if int(y["target"])!=int(target):
                    raise ValueError
                hits,diag,passed = y["hits"],y["diag"],bool(y["passed"])
            reused += 1
        except (ValueError,KeyError,TypeError,OSError,EOFError):
            # Permite que leitores de um mapeamento antigo concluam a avaliação.
            path.unlink(missing_ok=True)
            if model is None or model[0]!=end:
                local = deepcopy(config)
                local["scoring"]["seed"] = cfg["random_seed"]
                engine = ScoringEngine(local).fit(prefix,strategies=["original_weights","equal_weights","regularized_marginal"])
                model = end,engine
            engine = model[1]
            block = np.lib.format.open_memmap(path,mode="w+",shape=(len(masks),),dtype=dtype)
            batch = config["scoring"]["batch_size"]
            for i in range(0,len(masks),batch):
                m = masks[i:i+batch]
                section = block[i:i+len(m)]
                section["mask"] = m
                section["ok"] = engine.pipeline.mask(m)
                v = engine.transform(m)
                section["x"] = np.column_stack([v[k] for k in COLUMNS])
            block.flush()
            # Diagnóstico fora do conjunto de seleção, mesmo para resultados excluídos.
            hits = common_count(masks,target).astype("u1")
            diag = np.array([v[0] for v in _ordered(engine.transform([target]))],dtype="f4")
            passed = bool(engine.pipeline.mask([target])[0])
            np.savez(labels,target=target,hits=hits,diag=diag,passed=passed)
            info = dict(key=key,sha=_checksum(path),labels=_checksum(labels),
                        settings=json.dumps(engine.pipeline.settings,sort_keys=True))
            meta.write_text(json.dumps(info))
        pool = Candidates(block["mask"],block["x"],block["ok"],size is None,seed)
        result.append(Evaluation(t,start,end,pool,int(target),hits,diag,passed,info["settings"]))
    print(f"{len(result)} cortes em {perf_counter()-tic:.2f}s, {reused} do cache",flush=True)
    return result


def _ordered(values):
    return [values[g] for g in COLUMNS]


def strategy_specs(config):
    engine = ScoringEngine(config)
    registry = {}
    for name in engine.registry:
        spec = engine.strategy_weights(name)
        registry[name] = dict(filtered=engine.filtered(name),random="random" in spec,
                              w=[spec.get(k,0.) for k in COLUMNS])
    return registry


def predict(pool,spec,k,seed=0,ranking=None):
    """Não recebe o resultado, os acertos nem os scores diagnósticos."""
    options = ranking or {}
    valid = pool.approved if spec.get("filtered",True) else None
    if valid is not None and valid.sum()<k:
        raise ValueError("Menos de K candidatas após filtros")
    if spec.get("random"):
        scores = random_keys(pool.masks,seed+pool.seed)
    else:
        w = np.asarray(spec["w"],dtype=float)
        scores = np.einsum("ij,j->i",pool.components[:,:len(w)],w)
    asc = options.get("ascending",False)
    key = scores if valid is None else np.where(valid,scores,np.inf if asc else -np.inf)
    div = spec.get("diversify")
    n = k if not div else min(int(valid.sum()) if valid is not None else len(key),max(k,div["pool"]))
    idx = rank_indices(pool.masks,np.nan_to_num(key),n,asc,options.get("ties","deterministic"),pool.seed)
    if div:
        chosen = diversify(pool.masks[idx],-scores[idx] if asc else scores[idx],dict(div,count=k))
        if len(chosen)!=k:
            raise ValueError("Diversificação incompatível com K")
        idx = idx[[i for i,_ in chosen]]
    return idx,scores


def variants(config):
    base = weights(config["weights"])
    result = {}
    for i,name in enumerate(GROUPS):
        w = base.copy()
        w[i] = 0
        if w.sum():
            result["sem_"+name] = dict(w=(w/w.sum()).tolist())
    result["sem_exclusao"] = dict(w=base,filtered=False)
    result["diversificado"] = dict(w=base,diversify=dict(config["scoring"]["diversification"],penalty=.3))
    return result
