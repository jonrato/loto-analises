"""Comandos locais sem dependência de Streamlit."""
import json
from pathlib import Path

from .data_updater import checked, check_latest, update, history_lock
from .prediction_registry import Registry, serialize
from .predictor import Predictor, export
from .strategies import Strategies
from .validator import validate_draws

ACTIONS = ("validate","check","update","generate","register","evaluate","strategies","history")


def local_command(args,cfg):
    action = args.block
    path = Path(cfg["data"]["path"])
    if action=="strategies":
        catalog = Strategies(cfg)
        result = [dict(catalog.describe(s),avaliacoes=catalog.evidence(s).to_dict("records"))
                  for s in catalog.names()]
    elif action=="history":
        result = Registry().records(args.target,args.strategy,args.status)
    elif action=="update":
        if not args.xlsx and not args.download:
            raise ValueError("Informe --xlsx ARQUIVO ou --download")
        result = update(path,args.xlsx,Registry())
    else:
        df = checked(path)
        if action=="validate":
            result = validate_draws(df)
        elif action=="check":
            result = check_latest(df)
        elif action=="evaluate":
            result = dict(avaliadas=Registry().evaluate(df))
        else:
            run = Predictor(cfg,df).generate(args.strategy or "random_baseline",
                args.k if args.k is not None else 10,args.random_seed if args.random_seed is not None else 42,
                args.sample,args.window,args.weights,json.loads(args.filters) if args.filters else None,
                json.loads(args.diversify) if args.diversify else None)
            if action=="register" or args.register:
                with history_lock(path):
                    Registry().register(run,checked(path))
                run = next(r for r in Registry().records() if r["id"]==run["id"])
            dest = export(run,args.output or "data/processed/exports")
            result = {key:run[key] for key in ("id","target","strategy","candidates","approved","k","seconds")}
            result.update(destino=str(dest),status=run.get("status","sem registro"))
    raw = serialize(result)
    if args.output and action not in ("generate","register"):
        with Path(args.output).open("x") as f:
            f.write(raw)
    print(raw)
