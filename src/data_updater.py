"""Dados oficiais. A consulta remota nunca substitui a planilha por si só."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from .loader import load_draws, BALL_COLUMNS
from .validator import validate_draws

PORTAL = "https://loterias.caixa.gov.br/Paginas/lotofacil.aspx"
API = "https://servicebus2.caixa.gov.br/portaldeloterias/api/"
DOWNLOAD = "https://servicebus3.caixa.gov.br/portaldeloterias/api/resultados/download?modalidade=Lotof%C3%A1cil"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(df):
    return [[int(n),str(date.date()),*sorted(map(int,balls))]
            for n,date,*balls in df[["concurso","data",*BALL_COLUMNS]].itertuples(index=False,name=None)]


def fingerprint(df):
    return digest(json.dumps(canonical(df)).encode())


def checked(path):
    df = load_draws(path)
    if not validate_draws(df)["valid"]:
        raise ValueError("Planilha inválida. Verifique concursos, datas, lacunas e dezenas.")
    return df


def fetch(url):
    response = requests.get(url,timeout=(5,25),allow_redirects=False)
    if response.status_code!=200:
        raise ValueError(f"CAIXA retornou HTTP {response.status_code}. Importe o XLSX manualmente.")
    return response.content


def check_latest(df):
    record = json.loads(fetch(API+"lotofacil"))
    balls = sorted(int(v) for v in record["listaDezenas"])
    n = int(record["numero"])
    date = datetime.strptime(record["dataApuracao"],"%d/%m/%Y").date()
    if (record["tipoJogo"]!="LOTOFACIL" or n<1 or len(balls)!=15 or len(set(balls))!=15
            or min(balls)<1 or max(balls)>25):
        raise ValueError("Resposta incompatível com Lotofácil")
    if n<=len(df) and canonical(df.iloc[n-1:n])[0]!=[n,str(date),*balls]:
        raise ValueError(f"Divergência no concurso {n}")
    return dict(local=len(df),fonte=n,data=str(date),dezenas=balls,novos=max(0,n-len(df)))


@contextmanager
def history_lock(path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def update(path,source=None,registry=None,backups="data/backups",*,restore=False):
    """Recebe caminho ou bytes de XLSX. Sem fonte, solicita o download oficial."""
    path,backups = Path(path),Path(backups)
    if source is None:
        content,origin = fetch(DOWNLOAD),DOWNLOAD
    elif isinstance(source,bytes):
        content,origin = source,"XLSX enviado manualmente"
    else:
        content,origin = Path(source).read_bytes(),str(source)
    with history_lock(path), TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp)/"nova.xlsx"
        candidate.write_bytes(content)
        new = checked(candidate)
        old = None
        if path.exists():
            try:
                old = checked(path)
            except Exception:
                if not restore:
                    raise
        if old is not None:
            if len(new)<len(old):
                raise ValueError("Base incompleta. A atualização removeria concursos.")
            for a,b in zip(canonical(old),canonical(new)):
                if a!=b:
                    raise ValueError(f"Divergência no concurso {a[0]}. Base preservada.")
        stamp = now()
        backups.mkdir(exist_ok=True,parents=True)
        previous = len(old) if old is not None else 0
        info = dict(origem=origin,data=stamp,anterior=previous,ultimo=len(new),
                    novos=len(new)-previous,sha256=digest(content),historico=fingerprint(new))
        if len(new)>previous:
            if path.exists():
                saved = backups/(stamp.replace(":","-")+".xlsx")
                payload = path.read_bytes()
                saved.write_bytes(payload)
                saved.with_suffix(".sha256").write_text(digest(payload))
                info["backup"] = str(saved)
            os.replace(candidate,path)
        with (backups/"updates.jsonl").open("a",encoding="utf8") as log:
            log.write(json.dumps(info,ensure_ascii=False)+"\n")
        if registry is not None:
            info["avaliadas"] = registry.evaluate(new)
        return info


def restore_backup(path,backup,registry=None):
    file = Path(backup)
    if file.with_suffix(".sha256").read_text()!=digest(file.read_bytes()):
        raise ValueError("Checksum de backup inválido")
    return update(path,file,registry,file.parent,restore=True)
