"""Universo ordenado de máscaras uint32 e operações independentes do histórico."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .distributions import BITS, N, K, UNIVERSE, _universe_batches, to_masks

FORMAT = dict(format_version=1, count=UNIVERSE, dtype="uint32", total_numbers=N,
              draw_size=K, universe_size=UNIVERSE)
DEFAULT_CACHE = Path("data/processed/combinations")
BYTE_COUNTS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def bit_count(values):
    a = np.asarray(values, dtype=np.uint32)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(a)
    return BYTE_COUNTS[a.reshape(-1).view(np.uint8)].reshape(a.shape+(4,)).sum(-1)


def validate_masks(values):
    a = np.atleast_1d(values)
    if (a.ndim != 1 or not np.issubdtype(a.dtype,np.integer) or (a<0).any()
            or (a>=1<<N).any() or (bit_count(a)!=K).any()):
        raise ValueError("Máscara deve conter 15 bits ativos entre 0 e 24")
    return a.astype(np.uint32,copy=False)


def combination_to_mask(numbers):
    if np.ndim(numbers)!=1:
        raise ValueError("Esperada uma combinação")
    return to_masks(numbers)[0]


def mask_to_combination(mask):
    if np.ndim(mask)!=0:
        raise ValueError("Esperada uma máscara")
    return np.flatnonzero(validate_masks(mask)[0]&BITS)+1


def binary_to_masks(matrix):
    x = np.asarray(matrix)
    if (x.ndim!=2 or x.shape[1]!=N or not ((x==0)|(x==1)).all()
            or (x.sum(1)!=K).any()):
        raise ValueError("Matriz binária inválida")
    return x.astype(np.uint32)@BITS


def masks_to_binary(values):
    return ((validate_masks(values)[:,None]&BITS)!=0).astype(np.uint8)


def intersection(a,b):
    return np.bitwise_and(np.asarray(a,dtype=np.uint32),np.asarray(b,dtype=np.uint32))


def common_count(a,b):
    return bit_count(intersection(a,b))


def hamming_distance(a,b):
    return bit_count(np.asarray(a,dtype=np.uint32)^np.asarray(b,dtype=np.uint32))


def batches(values, size=100_000):
    if size<1:
        raise ValueError("Lote deve ser positivo")
    for i in range(0,len(values),size):
        yield values[i:i+size]


def generate_universe(batch_size=100_000):
    result = np.empty(UNIVERSE,dtype=np.uint32)
    pos = 0
    for batch in _universe_batches(batch_size):
        result[pos:pos+len(batch)] = batch
        pos += len(batch)
    if pos!=UNIVERSE:
        raise RuntimeError("Enumeração incompleta")
    result.sort()
    return result


def uniform_sample(count, seed=42, batch_size=100_000):
    """Sorteios independentes, sem reposição dentro de cada sorteio."""
    rng = np.random.default_rng(seed)
    result = np.empty(count,dtype=np.uint32)
    for batch in batches(result,batch_size):
        order = np.argpartition(rng.random((len(batch),N)),K-1,axis=1)[:,:K]
        batch[:] = np.bitwise_or.reduce(BITS[order],axis=1)
    return result


def validate_universe(values, batch_size=100_000):
    if values.shape!=(UNIVERSE,) or values.dtype!=np.uint32:
        raise ValueError("Formato incompatível")
    previous = 0
    for batch in batches(values,batch_size):
        validate_masks(batch)
        if batch[0]<=previous or (batch[1:]<=batch[:-1]).any():
            raise ValueError("Universo fora de ordem ou duplicado")
        previous = batch[-1]


def _checksum(path):
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda:file.read(1<<20),b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_universe(directory=DEFAULT_CACHE, *, mmap=True, batch_size=100_000, rebuild=False):
    root = Path(directory)
    root.mkdir(parents=True,exist_ok=True)
    path,meta = root/"all_combinations.npy",root/"metadata.json"
    if not rebuild:
        try:
            info = json.loads(meta.read_text(encoding="utf8"))
            if not isinstance(info,dict) or any(info.get(k)!=v for k,v in FORMAT.items()):
                raise ValueError("Metadados incompatíveis")
            datetime.fromisoformat(info["generated_at"])
            if info["sha256"]!=_checksum(path):
                raise ValueError("Checksum inválido")
            data = np.load(path,mmap_mode="r" if mmap else None,allow_pickle=False)
            validate_universe(data,batch_size)
            return data
        except (OSError,ValueError,EOFError,KeyError,TypeError):
            pass
    data = generate_universe(batch_size)
    validate_universe(data,batch_size)
    with TemporaryDirectory(dir=root) as tmp:
        array = Path(tmp)/path.name
        np.save(array,data,allow_pickle=False)
        info = dict(FORMAT,generated_at=datetime.now(timezone.utc).isoformat(),sha256=_checksum(array))
        metadata = Path(tmp)/meta.name
        metadata.write_text(json.dumps(info,indent=2),encoding="utf8")
        array.replace(path)
        metadata.replace(meta)
    return np.load(path,mmap_mode="r",allow_pickle=False) if mmap else data


def top_scored(scored_batches, k):
    """Recebe pares (máscaras, scores externos) e retém apenas os k maiores."""
    if k<1:
        raise ValueError("k deve ser positivo")
    best = np.empty(0,dtype=[("mask","u4"),("score","f8")])
    for masks,scores in scored_batches:
        masks = validate_masks(masks)
        scores = np.asarray(scores,dtype=float)
        if masks.shape!=scores.shape or not np.isfinite(scores).all():
            raise ValueError("Scores incompatíveis")
        chunk = np.empty(len(masks),dtype=best.dtype)
        chunk["mask"],chunk["score"] = masks,scores
        combined = np.concatenate((best,chunk))
        if len(combined)>k:
            combined = combined[np.argpartition(combined["score"],-k)[-k:]]
        best = combined
    return best[np.argsort(-best["score"])]
