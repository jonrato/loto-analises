"""Processos locais persistentes. Um único escritor pesado de cada vez."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from uuid import uuid4

from .data_updater import now, history_lock

ROOT = Path("data/processed/tasks")
ACTIVE = ("iniciando","executando")


def write(folder,state,**extra):
    path = folder/"status.json"
    tmp = folder/(uuid4().hex+".tmp")
    tmp.write_text(json.dumps(dict(state=state,time=now(),pid=os.getpid()) | extra))
    tmp.replace(path)


def status(folder):
    data = json.loads((folder/"status.json").read_text())
    if data["state"] in ACTIVE:
        try:
            os.kill(data["pid"],0)
        except ProcessLookupError:
            data["state"] = "interrompida"
    return data


def jobs(root=ROOT):
    return sorted([p.parent for p in root.glob("*/status.json")],
                  key=lambda d:d.stat().st_mtime,reverse=True)


def launch(block,config,root=ROOT):
    if block not in ("backtest","optimize","bt-benchmarks"):
        raise ValueError("Tarefa desconhecida")
    root.mkdir(parents=True,exist_ok=True)
    with history_lock(root/"queue"):
        if any(status(d)["state"] in ACTIVE for d in jobs(root)):
            raise ValueError("Já existe tarefa ativa")
        folder = root/uuid4().hex
        folder.mkdir()
        (folder/"input.json").write_text(json.dumps(dict(block=block,config=config)))
        write(folder,"iniciando")
        with (folder/"log.txt").open("w") as log:
            try:
                process = subprocess.Popen([sys.executable,"-u","-m","src.tasks",str(folder)],
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                    env=dict(os.environ,MPLBACKEND="Agg"))
                write(folder,"executando",pid=process.pid)
            except Exception:
                write(folder,"falha")
                raise
    return folder


def cancel(folder):
    if status(folder)["state"] in ACTIVE:
        (folder/"cancel").touch()


def execute(folder):
    from .walk_forward import run_walk
    from .data_updater import checked
    from .statistics import build_binary_matrix
    request = json.loads((folder/"input.json").read_text())
    cfg = request["config"]
    df = checked(cfg["data"]["path"])
    from .backtesting import ALGORITHM, interval, origins
    opts = cfg["backtesting"]
    targets = interval(len(df),opts,"validation")
    manifest = dict(tarefa=folder.name,versao=ALGORITHM,base=len(df),
                    estrategias=opts["strategies"] or list(cfg["scoring"]["strategies"]),
                    cortes={t+1:end for t,_,end in origins(targets,opts)})
    if request["block"]=="optimize":
        manifest["estudo"] = opts["optimization"]["study"]
        manifest["estrategias"] = [*manifest["estrategias"],"optimized"]
    manifest["estrategias"] = sorted(set(manifest["estrategias"]) | {
        "filtered_random","random_baseline","original_weights"})
    (folder/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False))
    print(f"Base validada até {len(df)} • {request['block']}",flush=True)
    run_walk(request["block"],build_binary_matrix(df),df.data.to_numpy(),cfg,
             folder/"results",study_root=Path("data/processed/optimization"))


def supervise(folder):
    with history_lock(folder.parent/"queue"):
        write(folder,"executando")
    child = subprocess.Popen([sys.executable,"-u","-m","src.tasks",str(folder),"worker"])
    try:
        while child.poll() is None:
            if (folder/"cancel").exists():
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                write(folder,"cancelada")
                return
            time.sleep(.3)
        write(folder,"concluída" if not child.returncode else "falha",code=child.returncode)
    finally:
        if child.poll() is None:
            child.terminate()


if __name__=="__main__":
    folder = Path(sys.argv[1])
    try:
        if len(sys.argv)>2:
            execute(folder)
        else:
            supervise(folder)
    except Exception:
        write(folder,"falha")
        raise
