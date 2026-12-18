"""Estrutura do volante 5×5. A dezena 1 ocupa o bit menos significativo."""
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from .statistics import TOTAL_NUMBERS as N, DRAW_SIZE as K

UNIVERSE = comb(N, K)
NUMBERS = np.arange(1, N+1)
BITS = np.uint32(1) << np.arange(N, dtype=np.uint32)
LEFT = np.uint32(BITS[::5].sum())
RIGHT = LEFT << np.uint32(4)
GROUPS = ("ranges", "arithmetic", "digits", "spatial")
SIZES = {"pares": 12, "impares": 13, "moldura": 16, "miolo": 9,
         "diagonal_principal": 5, "diagonal_secundaria": 5, "baixas": 13,
         "altas": 12, "primos": 9, "multiplos_3": 8, "fibonacci": 7}
SIZES.update({f"{axis}_{i}": 5 for axis in ("linha","coluna") for i in range(1,6)})
SIZES.update({f"final_{i}": int((NUMBERS%10==i).sum()) for i in range(10)})
JOINT = ("linhas_conjuntas","colunas_conjuntas")


def sum_law():
    """Contagem exata por cardinalidade e soma de subconjuntos."""
    dp = np.zeros((K+1, NUMBERS[-K:].sum()+1), dtype=np.int64)
    dp[0,0] = 1
    for number in NUMBERS:
        dp[1:,number:] += dp[:-1,:-number].copy()
    return pd.Series(dp[K,120:]/UNIVERSE, index=np.arange(120,271))


def hypergeom_law(size):
    support = np.arange(max(0,K+size-N),min(size,K)+1)
    return pd.Series(hypergeom.pmf(support,N,size,K), index=support)


def to_masks(candidates):
    rows = np.atleast_2d(np.asarray(candidates))
    if (rows.ndim!=2 or rows.shape[1]!=K or not np.issubdtype(rows.dtype,np.integer)
            or (rows<1).any() or (rows>N).any() or (np.diff(np.sort(rows,axis=1))==0).any()):
        raise ValueError("Cada combinação exige 15 dezenas distintas de 1 a 25")
    return np.bitwise_or.reduce(BITS[rows-1],axis=1)


def _components(masks):
    """Inunda cada componente ortogonal em paralelo, sem atravessar linhas."""
    remaining = masks.copy()
    count = np.zeros(len(masks),dtype=int)
    while remaining.any():
        count += remaining!=0
        seen = remaining & -remaining
        while True:
            neighbors = ((seen & ~LEFT)>>1) | ((seen & ~RIGHT)<<1) | (seen>>5) | (seen<<5)
            expanded = seen | (neighbors & remaining)
            if np.array_equal(seen,expanded):
                break
            seen = expanded
        remaining ^= seen
    return count


def _runs(x):
    # Índices de início e fim aparecem na mesma ordem por concurso.
    edges = np.diff(x.astype(np.int8),axis=1,prepend=np.int8(0),append=np.int8(0))
    row, start = np.nonzero(edges==1)
    lengths = np.nonzero(edges==-1)[1]-start
    n = np.bincount(row,minlength=len(x))
    out = np.zeros((len(x),N-K+1),dtype=np.int8)
    out[row, np.arange(len(row))-np.repeat(n.cumsum()-n,n)] = lengths
    return out,n


def _extract(masks, groups, details=False):
    x = (masks[:,None] & BITS)!=0
    board = x.reshape(-1,5,5)
    rows, cols = board.sum(2), board.sum(1)
    center = board[:,1:4,1:4].sum((1,2))
    values = np.nonzero(x)[1].reshape(-1,K)+1
    gaps = np.diff(values,axis=1)
    runs, n = _runs(x)
    even = x[:,1::2].sum(1)
    data = dict(pares=even, impares=K-even, soma=values.sum(1),
                moldura=K-center, miolo=center,
                diagonal_principal=x[:,::6].sum(1), diagonal_secundaria=x[:,4:21:4].sum(1),
                adj_horizontal=(board[:,:,1:] & board[:,:,:-1]).sum((1,2)),
                adj_vertical=(board[:,1:] & board[:,:-1]).sum((1,2)),
                adj_diagonal=((board[:,1:,1:] & board[:,:-1,:-1]).sum((1,2)) +
                              (board[:,1:,:-1] & board[:,:-1,1:]).sum((1,2))),
                componentes=_components(masks), sequencias=n, maior_sequencia=runs.max(1),
                menor_sequencia=np.where(runs==0,K+1,runs).min(1),
                isoladas=(runs==1).sum(1), consecutivos=K-n,
                maior_intervalo=gaps.max(1), media_intervalos=gaps.mean(1).round(10),
                variancia_intervalos=gaps.var(1).round(10))
    for i in range(1,6):
        data[f"sequencias_{i}"] = (runs==i).sum(1)
    data["sequencias_6_mais"] = (runs>=6).sum(1)
    for name,counts in [("linha",rows),("coluna",cols)]:
        for j in range(5):
            data[f"{name}_{j+1}"] = counts[:,j]
        data[name+"s_cheias"] = (counts==5).sum(1)
        data[name+"s_vazias"] = (counts==0).sum(1)
        data[name+"s_conjuntas"] = counts @ (10**np.arange(4,-1,-1))
    if groups.get("ranges",True):
        data["baixas"] = x[:,:13].sum(1)
        data["altas"] = K-data["baixas"]
        data["amplitude"] = values[:,-1]-values[:,0]
    if groups.get("arithmetic",True):
        data["primos"] = x[:,[1,2,4,6,10,12,16,18,22]].sum(1)
        data["multiplos_3"] = x[:,2::3].sum(1)
        data["fibonacci"] = x[:,[0,1,2,4,7,12,20]].sum(1)
    if groups.get("digits",True):
        for j in range(10):
            data[f"final_{j}"] = x[:,(j-1)%10::10].sum(1)
    if groups.get("spatial",True):
        axis = np.arange(1,6)
        r,c = rows@axis, cols@axis
        data["centro_linha"] = (r/K).round(10)
        data["centro_coluna"] = (c/K).round(10)
        data["dispersao"] = ((K*((rows+cols)@(axis**2))-r*r-c*c)/K**2).round(10)
    if details:
        data["comprimentos"] = [" ".join(map(str,v[:m])) for v,m in zip(runs,n)]
        data["intervalos"] = [" ".join(map(str,v)) for v in gaps]
    return data,gaps


def extract_features(candidates, *, bitmask=False, groups=None, batch_size=16384):
    """Uma linha por combinação, inclusive na entrada individual."""
    if bitmask:
        raw = np.atleast_1d(np.asarray(candidates))
        if (raw.ndim!=1 or not np.issubdtype(raw.dtype,np.integer)
                or (raw<0).any() or (raw>=1<<N).any()):
            raise ValueError("Máscara inválida")
        masks = raw.astype(np.uint32)
    else:
        masks = to_masks(candidates)
    if batch_size<1 or not len(masks):
        raise ValueError("Lote inválido")
    frames = []
    for start in range(0,len(masks),batch_size):
        batch = masks[start:start+batch_size]
        if bitmask and not (((batch[:,None]&BITS)!=0).sum(1)==K).all():
            raise ValueError("Máscara deve conter 15 dezenas")
        frames.append(pd.DataFrame(_extract(batch,groups or {},True)[0]))
    return pd.concat(frames,ignore_index=True)


def _universe_batches(size):
    """Produto de metades de 12 e 13 bits com cardinalidades complementares."""
    if size<1:
        raise ValueError("Lote inválido")
    lo,hi = [np.arange(1<<k,dtype=np.uint32) for k in (12,13)]
    nl,nh = [np.array([int(v).bit_count() for v in a]) for a in (lo,hi)]
    for k in range(K-13,13):
        a,b = lo[nl==k], hi[nh==K-k]<<12
        total = len(a)*len(b)
        for start in range(0,total,size):
            idx = np.arange(start,min(start+size,total))
            yield a[idx//len(b)] | b[idx%len(b)]


def exact_references(groups=None,batch_size=16384):
    """Enumera somente para as leis sem fórmula simples e verifica massa total."""
    from collections import Counter
    hist = {}
    for masks in _universe_batches(batch_size):
        data,_ = _extract(masks,groups or {})
        for name,values in data.items():
            if name in SIZES:
                continue
            keys,counts = np.unique(values,return_counts=True)
            hist.setdefault(name,Counter()).update(dict(zip(keys,counts)))
    refs = {name:pd.Series(dict(counts)).sort_index()/UNIVERSE for name,counts in hist.items()}
    refs.update({name:hypergeom_law(SIZES[name]) for name in data if name in SIZES})
    sums = sum_law()
    if not np.allclose(refs["soma"].reindex(sums.index),sums,rtol=0,atol=1e-14):
        raise ValueError("Divergência entre enumeração e soma por programação dinâmica")
    refs["soma"] = sums
    for name in JOINT:
        codes = refs[name].index.to_numpy()
        occupancies = (codes[:,None] // (10**np.arange(4,-1,-1))) % 10
        multiplicity = np.array([comb(5,k) for k in range(6)])[occupancies].prod(1)
        if not np.array_equal(multiplicity,np.rint(refs[name]*UNIVERSE)):
            raise ValueError("Ocupações incompatíveis com a hipergeométrica multivariada")
        refs[name] = pd.Series(multiplicity/UNIVERSE, index=codes)
    # Para um espaçamento específico g, restam 10-(g-1) ausências em 15 lacunas.
    refs["intervalo"] = pd.Series({g:comb(N-g,K-1)/UNIVERSE for g in range(1,N-K+2)})
    for name,law in refs.items():
        if not np.isclose(law.sum(),1):
            raise ValueError(f"Massa inválida em {name}")
    return refs


def fit_references(history, laws, stop=None):
    """Ajusta frequências no prefixo [0, stop), excluindo o alvo."""
    if stop is not None and not 0 < stop <= len(history):
        raise ValueError("Corte inválido")
    past = history.iloc[:stop]
    if past.empty:
        raise ValueError("Histórico vazio")
    result = {}
    for name,law in laws.items():
        if name=="intervalo":
            values = np.fromstring(" ".join(past.intervalos),sep=" ",dtype=int)
        else:
            values = past[name].to_numpy()
        counts = pd.Series(values).value_counts().reindex(law.index,fill_value=0)
        if counts.sum()!=len(values):
            raise ValueError(f"Categoria fora do suporte de {name}")
        result[name] = pd.DataFrame(dict(contagem=counts,empirica=counts/len(values),teorica=law))
    return result


def structural_measures(features, fitted):
    """Medidas marginais por padrão, sem produzir escore conjunto."""
    result = {}
    for name,table in fitted.items():
        if name=="intervalo":
            continue
        observed = features[name]
        ref = table.loc[observed.to_numpy()]
        p,q = ref.empirica.to_numpy(),ref.teorica.to_numpy()
        result[name+"_empirica"] = p
        result[name+"_teorica"] = q
        result[name+"_razao"] = p/q
        result[name+"_raridade_bits"] = -np.log2(q)
        if name not in JOINT:
            for col in ("empirica","teorica"):
                result[name+"_desvio_"+col] = observed.to_numpy()-table.index.to_numpy()@table[col].to_numpy()
    return pd.DataFrame(result,index=features.index)
