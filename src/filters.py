"""Ajuste por prefixo, aplicação de regras e auditoria em lotes."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

from .combinations import batches, validate_masks, common_count, bit_count
from .distributions import BITS, K, NUMBERS, _runs

HISTORY = "exclude_previous_draws"
REQUIRED = "include_numbers"
FORBIDDEN = "exclude_numbers"
LIMITS = {"pares":(2,12),"impares":(3,13),"moldura":(6,15),"miolo":(0,9),
          "baixas":(3,13),"altas":(2,12),"primos":(0,9),"repeticoes":(5,15),
          "soma":(120,270),"linhas":(0,5),"colunas":(0,5),
          "maior_sequencia":(2,15),"isoladas":(0,10)}
ORDER = (REQUIRED,FORBIDDEN,HISTORY,*LIMITS)
BOARD = BITS.reshape(5,5)
REGIONS = {"pares": BITS[1::2].sum(dtype=np.uint32),
           "miolo": BOARD[1:4,1:4].sum(dtype=np.uint32),
           "baixas": BITS[:13].sum(dtype=np.uint32),
           "primos": BITS[[1,2,4,6,10,12,16,18,22]].sum(dtype=np.uint32)}
COMPLEMENTS = {"impares":"pares","moldura":"miolo","altas":"baixas"}


def number_mask(numbers):
    if any(type(i) is not int or not 1<=i<=25 for i in numbers) or len(set(numbers))!=len(numbers):
        raise ValueError("Lista de dezenas inválida")
    return np.uint32(sum(1<<(i-1) for i in numbers))


class FeatureBatch:
    """Materializa cada atributo só quando usado. Repetições dependem da origem."""
    def __init__(self,masks):
        self.masks = masks
        self.cache = {}

    def retain(self,ok):
        """Reduz também os atributos já calculados para as próximas regras."""
        if not ok.all():
            self.masks = self.masks[ok]
            self.cache = {k:v[ok] for k,v in self.cache.items()}

    def values(self,name,last=None):
        if name=="repeticoes":
            if last is None:
                raise ValueError("Repetições exigem concurso anterior")
            return common_count(self.masks,last)
        if name not in self.cache:
            if name in COMPLEMENTS:
                v = K-self.values(COMPLEMENTS[name])
            elif name in REGIONS:
                v = common_count(self.masks,REGIONS[name])
            elif name in ("linhas","colunas"):
                regions = BOARD.sum(axis=1 if name=="linhas" else 0,dtype=np.uint32)
                v = common_count(self.masks[:,None],regions)
            elif name=="soma":
                v = ((self.masks[:,None]&BITS)!=0)@NUMBERS
            elif name in ("maior_sequencia","isoladas"):
                runs,_ = _runs((self.masks[:,None]&BITS)!=0)
                self.cache["maior_sequencia"] = runs.max(1)
                self.cache["isoladas"] = (runs==1).sum(1)
                return self.cache[name]
            else:
                raise ValueError(name)
            self.cache[name] = v
        return self.cache[name]


def _limits(name,rule,defaults,past,stop):
    low,high = LIMITS[name]
    mode = rule.get("mode","fixed")
    if mode=="adaptive":
        opts = {**defaults,**rule}
        window = opts.get("window")
        lower,upper = opts.get("lower",.05),opts.get("upper",.95)
        if not 0<=lower<=upper<=1 or (window is not None and (type(window)!=int or window<1)):
            raise ValueError(f"Quantis ou janela inválidos em {name}")
        start = max(0,stop-window) if window else 0
        if name=="repeticoes":
            if stop-start<2:
                raise ValueError("Repetições adaptativas exigem pelo menos dois concursos")
            v = common_count(past.masks[start+1:stop],past.masks[start:stop-1])
        else:
            v = past.values(name)[start:stop]
        if not len(v):
            raise ValueError(f"Histórico insuficiente para {name}")
        a = np.floor(np.quantile(v,lower,axis=0)).astype(int)
        b = np.ceil(np.quantile(v,upper,axis=0)).astype(int)
        return dict(mode=mode,window=window,lower=lower,upper=upper,min=a.tolist(),max=b.tolist())
    if mode!="fixed" or (rule.get("min") is None and rule.get("max") is None):
        raise ValueError(f"Defina limites fixos ou modo adaptativo em {name}")
    a = low if rule.get("min") is None else rule["min"]
    b = high if rule.get("max") is None else rule["max"]
    if type(a)!=int or type(b)!=int or not low<=a<=b<=high:
        raise ValueError(f"Limites inválidos para {name}")
    return dict(mode=mode,min=a,max=b)


def _in_bounds(v,limits):
    ok = (v>=limits["min"]) & (v<=limits["max"])
    return ok.all(1) if ok.ndim==2 else ok


class FilterPipeline:
    def __init__(self):
        self.rules = {}
        self.settings = {}
        self.enabled = []
        self.stats = pd.DataFrame()
        self.empty_at = None

    def register(self,name,fn,settings=None,enabled=True):
        """Uma regra pública recebe uint32[] e devolve bool[]."""
        if name in self.rules:
            raise ValueError(f"Filtro duplicado: {name}")
        self.rules[name] = lambda batch,index: fn(batch.masks[index])
        self.settings[name] = settings or {}
        self.enable(name,enabled)
        return self

    def enable(self,name,active=True):
        if name not in self.rules:
            raise KeyError(name)
        if active and name not in self.enabled:
            self.enabled.append(name)
        if not active and name in self.enabled:
            self.enabled.remove(name)

    def reorder(self,names):
        if len(set(names))!=len(names) or set(names)-set(self.rules):
            raise ValueError("Ordem inválida")
        self.enabled = [n for n in dict.fromkeys([*names,*self.enabled]) if n in self.enabled]

    def evaluate(self,batch,name,index=slice(None)):
        ok = np.asarray(self.rules[name](batch,index))
        if ok.dtype!=bool or ok.shape!=batch.masks[index].shape:
            raise ValueError(f"Máscara de aprovação inválida em {name}")
        return ok

    def mask(self,masks,name=None):
        batch = FeatureBatch(validate_masks(masks))
        if name is not None:
            return self.evaluate(batch,name)
        idx = np.arange(len(batch.masks))
        result = np.zeros(len(idx),dtype=bool)
        for key in self.enabled:
            if not len(idx):
                break
            ok = self.evaluate(batch,key)
            idx = idx[ok]
            batch.retain(ok)
        result[idx] = True
        return result

    def apply(self,masks):
        return np.atleast_1d(masks)[self.mask(masks)]

    def approved_batches(self,universe,batch_size=100_000,individual=False):
        """Estatísticas consolidadas ao esgotar o iterador."""
        total = len(universe)
        metrics = {n:[0,0,0.] for n in self.enabled}
        final = 0
        self.empty_at = None
        for masks in batches(universe,batch_size):
            batch = FeatureBatch(validate_masks(masks))
            for name in self.enabled:
                if not len(batch.masks):
                    break
                start = perf_counter()
                ok = self.evaluate(batch,name)
                received = len(ok)
                if not individual:
                    batch.retain(ok)
                approved = int(ok.sum()) if individual else len(batch.masks)
                counts = metrics[name]
                counts[0] += received
                counts[1] += approved
                counts[2] += perf_counter()-start
            if not individual:
                final += len(batch.masks)
                if len(batch.masks):
                    yield batch.masks
        records = []
        for name,(received,approved,seconds) in metrics.items():
            if received and not approved and not individual:
                self.empty_at = name
            records.append(dict(filtro=name,configuracao=json.dumps(self.settings[name],sort_keys=True),
                recebidas=received,aprovadas=approved,removidas=received-approved,
                percentual_removido=100*(received-approved)/received if received else np.nan,
                percentual_acumulado=100*(total-approved)/total if total and not individual else np.nan,
                segundos=seconds,candidatos_finais=approved if individual else final))
        self.stats = pd.DataFrame(records,columns=["filtro","configuracao","recebidas","aprovadas",
            "removidas","percentual_removido","percentual_acumulado","segundos","candidatos_finais"])
        self.final_count = final


def fit_pipeline(history,config,stop=None,*,features=None):
    """O concurso de índice stop nunca participa do ajuste."""
    end = len(history) if stop is None else stop
    if not 0<=end<=len(history):
        raise ValueError("Corte inválido")
    prefix = validate_masks(history[:end]) if end else np.empty(0,dtype=np.uint32)
    past = features if features is not None else FeatureBatch(prefix)
    pipeline = FilterPipeline()
    if set(config.get("limits",{}))-LIMITS.keys():
        raise ValueError("Filtro estrutural desconhecido")
    required = number_mask(config.get(REQUIRED,[]))
    excluded = number_mask(config.get(FORBIDDEN,[]))
    if required&excluded or bit_count(required)>K or bit_count(excluded)>25-K:
        raise ValueError("Inclusões e exclusões incompatíveis")
    if required:
        pipeline.register(REQUIRED,lambda x:(x&required)==required,config[REQUIRED])
    if excluded:
        pipeline.register(FORBIDDEN,lambda x:(x&excluded)==0,config[FORBIDDEN])
    if config.get(HISTORY,True):
        seen = np.unique(prefix)
        pipeline.register(HISTORY,lambda x:~np.isin(x,seen,kind="sort"),
                          dict(distintas=len(seen),duplicadas=end-len(seen)))
    last = prefix[-1] if end else None
    for name in LIMITS:
        rule = config.get("limits",{}).get(name,{})
        if not rule.get("enabled",False):
            continue
        if name=="repeticoes" and last is None:
            raise ValueError("Repetições exigem histórico")
        bounds = _limits(name,rule,config.get("adaptive",{}),past,end)
        if name in ("linhas","colunas") and not (np.broadcast_to(bounds["min"],5).sum()<=K<=np.broadcast_to(bounds["max"],5).sum()):
            raise ValueError(f"Ocupação impossível em {name}")
        pipeline.settings[name] = bounds
        pipeline.rules[name] = lambda batch,index,n=name,b=bounds: _in_bounds(
            batch.values(n,last)[index],b)
        pipeline.enable(name)
    for a,b in COMPLEMENTS.items():
        if a in pipeline.settings and b in pipeline.settings:
            left,right = pipeline.settings[a],pipeline.settings[b]
            if left["min"]+right["min"]>K or left["max"]+right["max"]<K:
                raise ValueError(f"Limites incompatíveis em {a} e {b}")
    order = config.get("order",[])
    if set(order)-set(ORDER) or len(set(order))!=len(order):
        raise ValueError("Ordem de filtros inválida")
    pipeline.reorder([n for n in order if n in pipeline.rules])
    return pipeline
