"""Snapshots locais imutáveis por execução. Avaliações são registros separados."""
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import re
from zoneinfo import ZoneInfo

import numpy as np

from .combinations import binary_to_masks, common_count, validate_masks, mask_to_combination
from .data_updater import digest, now, fingerprint
from .evaluation import metrics
from .statistics import build_binary_matrix
from .validator import validate_draws


def serialize(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,
                      default=lambda v:v.item() if isinstance(v,np.generic) else str(v))


def assess(record,df):
    i = record["target"]-1
    official = df.iloc[i]
    result = int(binary_to_masks(build_binary_matrix(df.iloc[i:i+1]))[0])
    day = official.data.date()
    status = "prospectiva"
    for key in ("generated","registered","imported"):
        if key not in record:
            continue
        local = datetime.fromisoformat(record[key]).astimezone(ZoneInfo("America/Sao_Paulo"))
        if local.date()>=day:
            status = "retrospectiva" if local.date()>day else "anterioridade incerta"
            if status=="retrospectiva":
                break
    if max(record["known_at_registration"],record.get("known_at_import",0))>=record["target"]:
        status = "retrospectiva"
    if fingerprint(df.iloc[:i])!=record["history"]:
        status = "inválida"
    ev = dict(status=status,official=result,date=str(day),evaluated=now())
    for key in ("games","baseline"):
        h = common_count([g["mask"] for g in record[key]],result).astype(int)
        ev[key] = dict(hits=h.tolist(),**metrics(h))
    ev["difference"] = ev["games"]["media"]-ev["baseline"]["media"]
    return ev


class Registry:
    def __init__(self,path="data/processed/predictions.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True,parents=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, target INTEGER,
              strategy TEXT, snapshot TEXT NOT NULL, checksum TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS assessments(id TEXT PRIMARY KEY REFERENCES runs(id),
              result TEXT NOT NULL, checksum TEXT NOT NULL);
            """)

    @staticmethod
    def _validate(record,df):
        if not validate_draws(df)["valid"]:
            raise ValueError("Histórico inválido")
        cutoff = record["cutoff"]
        if (record["target"]!=cutoff+1 or cutoff>len(df)
                or fingerprint(df.iloc[:cutoff])!=record["history"]):
            raise ValueError("Histórico de geração incompatível")
        for key in ("games","baseline"):
            masks = validate_masks([g["mask"] for g in record[key]])
            if len(masks)!=record["k"] or len(np.unique(masks))!=len(masks):
                raise ValueError("Carteiras devem conter K jogos distintos")

    def register(self,record,df):
        self._validate(record,df)
        snapshot = serialize(dict(record,registered=now(),known_at_registration=len(df)))
        with closing(sqlite3.connect(self.path)) as db, db:
            try:
                db.execute("INSERT INTO runs VALUES(?,?,?,?,?)",
                           (record["id"],record["target"],record["strategy"],snapshot,digest(snapshot.encode())))
            except sqlite3.IntegrityError as exc:
                raise ValueError("Execução já registrada") from exc
        self.evaluate(df)
        return record["id"]

    def import_json(self,content,df):
        """Restaura snapshots registrados em lote e recalcula resultados com a base atual."""
        batch = json.loads(content)
        if isinstance(batch,dict):
            batch = [batch]
        if not isinstance(batch,list) or not 1 <= len(batch) <= 500:
            raise ValueError("Importe de 1 a 500 registros por arquivo.")
        stamp = now()
        with closing(sqlite3.connect(self.path)) as db, db:
            for source in batch:
                if not isinstance(source,dict):
                    raise ValueError("Registro JSON inválido")
                record = {k:v for k,v in source.items() if k not in ("checksum","status","evaluation")}
                checksum = digest(serialize(record).encode())
                if checksum != source.get("checksum"):
                    raise ValueError("Registro sem checksum válido. Exporte pelo Histórico experimental.")
                if (not re.fullmatch(r"[0-9a-f]{32}",record["id"]) or
                        not re.fullmatch(r"[A-Za-z0-9_-]{1,60}",record["strategy"]) or
                        not 1 <= record["cutoff"] <= len(df) or not 1 <= record["k"] <= 1000):
                    raise ValueError("Registro incompatível com a base ou os limites de importação")
                for key in ("generated","registered"):
                    if datetime.fromisoformat(record[key]).tzinfo is None:
                        raise ValueError("Horário sem fuso")
                self._validate(record,df)
                for game in record["games"]+record["baseline"]:
                    if game["numbers"] != mask_to_combination(game["mask"]).tolist():
                        raise ValueError("Dezenas incompatíveis com a máscara")
                record.update(imported=stamp,known_at_import=len(df),source_checksum=checksum)
                payload = serialize(record)
                try:
                    db.execute("INSERT INTO runs VALUES(?,?,?,?,?)",
                        (record["id"],record["target"],record["strategy"],payload,digest(payload.encode())))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("ID já registrado. Nenhum registro foi importado.") from exc
                if record["target"] <= len(df):
                    result = serialize(assess(record,df))
                    db.execute("INSERT INTO assessments VALUES(?,?,?)",(record["id"],result,digest(result.encode())))
        return len(batch)

    def records(self,target=None,strategy=None,status=None):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT r.id,r.snapshot,r.checksum,a.result,a.checksum FROM runs r
                LEFT JOIN assessments a ON r.id=a.id WHERE (? IS NULL OR r.target=?)
                AND (? IS NULL OR r.strategy=?) ORDER BY r.rowid DESC""",
                (target,target,strategy,strategy)).fetchall()
        records = []
        for uid,raw,sha,e,esha in rows:
            if digest(raw.encode())!=sha or (e and digest(e.encode())!=esha):
                record = dict(id=uid,status="inválida",error="Checksum divergente")
            else:
                evaluation = json.loads(e) if e else {}
                record = dict(json.loads(raw),checksum=sha,evaluation=evaluation,
                              status=evaluation.get("status","pendente"))
            if not status or record["status"]==status:
                records.append(record)
        return records

    def evaluate(self,df):
        if not validate_draws(df)["valid"]:
            raise ValueError("Histórico inválido")
        count = 0
        with closing(sqlite3.connect(self.path)) as db, db:
            for record in self.records(status="pendente"):
                if record["target"]<=len(df):
                    payload = serialize(assess(record,df))
                    count += db.execute("INSERT OR IGNORE INTO assessments VALUES(?,?,?)",
                        (record["id"],payload,digest(payload.encode()))).rowcount
        return count
