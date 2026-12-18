"""Estudos persistentes restritos às origens de validação."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import optuna
import pandas as pd
import yaml

from .backtesting import ALGORITHM, GROUPS, fingerprint, prepare, predict
from .evaluation import diagnostic
from .scoring import weights

optuna.logging.set_verbosity(optuna.logging.WARNING)
OBJECTIVES = ("excess","mean","best","ge11","ge12","percentile","relative","composite")


def trial_weights(trial):
    enabled = [trial.suggest_categorical("on_"+g,[True,False]) for g in GROUPS]
    raw = np.array([trial.suggest_float("w_"+g,0,1) for g in GROUPS])*enabled
    if not raw.sum():
        raise optuna.TrialPruned("Sem peso ativo")
    return weights(raw/raw.sum()).tolist()


def optional_config(trial,config):
    cfg = deepcopy(config)
    s,b = cfg["scoring"],cfg["backtesting"]
    for name in b["optimization"]["optional"]:
        if name=="windows":
            s["window_weights"] = [trial.suggest_float(f"janela_{i}",.01,1) for i in cfg["analysis"]["frequency_windows"]]
        elif name=="regularization":
            factor = trial.suggest_float("shrink",.1,10,log=True)
            s["regularization"] = {k:v*factor for k,v in s["regularization"].items()}
        elif name=="direction":
            for key in ("weighted_recent","relative"):
                s["directions"][key] = trial.suggest_categorical(key,[-1,0,1])
        elif name=="window":
            b["window"] = trial.suggest_categorical("window",["rolling","expanding"])
            b["rolling_size"] = trial.suggest_int("rolling_size",b["min_training"],max(b["min_training"],1000))
        elif name=="normalization":
            s["normalization"]["method"] = trial.suggest_categorical(name,["logistic","robust","minmax"])
        elif name=="diversification":
            s["diversification"].update(enabled=True,penalty=trial.suggest_float("penalty",0,1))
        elif name=="filters":
            cfg["filters"]["exclude_previous_draws"] = trial.suggest_categorical("exclude",[True,False])
            if trial.suggest_categorical("structural",[True,False]):
                cfg["filters"]["limits"].update(b["ablation_filter"])
        else:
            raise ValueError(name)
    return cfg


def optimized_spec(cfg,w):
    spec = {"w":weights(w).tolist()}
    d = cfg["scoring"]["diversification"]
    if d["enabled"]:
        spec["diversify"] = d
    return spec


def objective_metrics(hits,base,pct):
    mean = float(hits.mean())
    return dict(excess=mean-base,mean=mean,best=float(hits.max()),ge11=float(hits.max()>=11),
                ge12=float(hits.max()>=12),percentile=pct,relative=mean/base-1,
                composite=(mean-base)+.1*(float(hits.max())-9)+.1*float(hits.max()>=12))


def open_study(directory,metadata,original):
    root = Path(directory)
    root.mkdir(exist_ok=True,parents=True)
    name = metadata["study"]+"-"+fingerprint(metadata)[:16]
    storage = "sqlite:///"+str((root/"studies.sqlite3").resolve())
    sampler = optuna.samplers.TPESampler(seed=metadata["seed"])
    study = optuna.create_study(study_name=name,storage=storage,direction="maximize",
        sampler=sampler,pruner=optuna.pruners.MedianPruner(n_startup_trials=8,n_warmup_steps=2),
        load_if_exists=True)
    if study.user_attrs.get("metadata",metadata)!=metadata:
        raise ValueError("Estudo incompatível")
    study.set_user_attr("metadata",metadata)
    if not study.trials:
        params = {"on_"+g:bool(v) for g,v in zip(GROUPS,original)}
        params.update({"w_"+g:float(v) for g,v in zip(GROUPS,original)})
        study.enqueue_trial(params)
    return study


def optimize(config,validation_matrix,folds,baseline,metadata,directory,dates):
    opts = config["backtesting"]
    objective = opts["optimization"]["objective"]
    if objective not in OBJECTIVES:
        raise ValueError(objective)
    if len(validation_matrix)!=metadata["validation_end"] or any(
            not metadata["validation_start"]<=f.t<len(validation_matrix) for f in folds):
        raise ValueError("Otimização restrita à validação")
    original = weights(config["weights"])
    study = open_study(directory,metadata,original)
    n_trials = opts["modes"][opts["mode"]]["trials"]
    optional = opts["optimization"]["optional"]
    targets = [fold.t for fold in folds]
    def run(trial):
        w = trial_weights(trial)
        trial.set_user_attr("weights",w)
        cfg = optional_config(trial,config) if optional and trial.number else config
        spec = optimized_spec(cfg,w)
        origins = prepare(validation_matrix,targets,cfg) if cfg is not config else folds
        rows = []
        for i,f in enumerate(origins):
            ranking = cfg["scoring"]["ranking"]
            idx,s = predict(f.candidates,spec,opts["k"],ranking=ranking)
            pct = diagnostic(f,spec,0,s,idx,ranking)["percentil"]
            rows.append(objective_metrics(f.hits[idx],baseline[f.t+1],pct))
            if opts["optimization"]["pruning"] and (i+1)%max(1,len(folds)//5)==0 and i+1<len(folds):
                trial.report(float(np.mean([r[objective] for r in rows])),i+1)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        means = pd.DataFrame(rows).mean().to_dict()
        trial.set_user_attr("secondary",means)
        return means[objective]
    remaining = n_trials-sum(t.state.is_finished() for t in study.trials)
    if remaining>0:
        def progress(current, trial):
            print(f"Trial {trial.number+1}/{n_trials} • {trial.state.name}",flush=True)
        study.optimize(run,n_trials=remaining,callbacks=[progress])
    best = study.best_trial
    chosen = optional_config(optuna.trial.FixedTrial(best.params),config) if optional and best.number else config
    w = best.user_attrs["weights"]
    selected = dict(name="optimized",study=study.study_name,version=ALGORITHM,
        weights=dict(zip(GROUPS,w)),trial=best.number,objective=objective,validation=best.user_attrs["secondary"],
        metadata=metadata,config=chosen)
    # Identidade linear também permite recompor estudos anteriores em uint8.
    v = selected["validation"]
    v["composite"] = v["excess"]+.1*(v["best"]-9)+.1*v["ge12"]
    path = Path(directory)/(study.study_name+".yaml")
    path.write_text(yaml.safe_dump(selected,allow_unicode=True,sort_keys=False))
    table = []
    for t in study.trials:
        table.append(dict(study=study.study_name,trial=t.number,status=t.state.name,value=t.value,
            seconds=t.duration.total_seconds() if t.duration else None,
            params=json.dumps(t.params),**dict(zip(GROUPS,t.user_attrs.get("weights",[]))),
            **t.user_attrs.get("secondary",{})))
    df = pd.DataFrame(table)
    df["composite"] = df.excess+.1*(df.best-9)+.1*df.ge12
    complete = df.query("status=='COMPLETE'")
    # Sensibilidade marginal descritiva, não importância causal.
    importance = []
    for g in GROUPS:
        r = (complete[g].rank().corr(complete.value.rank()) if complete[g].nunique()>1
             and complete.value.nunique()>1 else np.nan)
        importance.append(dict(grupo=g,spearman=r,importancia=abs(r),completos=len(complete)))
    return selected,df,pd.DataFrame(importance)


def study_metadata(cfg,x,targets,periods):
    b = cfg["backtesting"]
    signature = deepcopy(cfg)
    for m in signature["backtesting"]["modes"].values():
        m.pop("trials",None)
    return dict(study=b["optimization"]["study"]+"-"+b["mode"],version=ALGORITHM,
        objective=b["optimization"]["objective"],seed=b["random_seed"],periods=periods,
        validation_start=targets[0],validation_end=targets[-1]+1,candidates=b["modes"][b["mode"]]["candidates"],
        history=hashlib.sha256(x[:targets[-1]+1].tobytes()).hexdigest(),config=fingerprint(signature))


def list_studies(directory):
    """Catálogo local para comparar objetivos e localizar estudos retomáveis."""
    db = Path(directory)/"studies.sqlite3"
    if not db.is_file():
        return pd.DataFrame()
    records = []
    for s in optuna.study.get_all_study_summaries(storage="sqlite:///"+str(db.resolve())):
        meta = s.user_attrs.get("metadata",{})
        records.append(dict(study=s.study_name,trials=s.n_trials,started=s.datetime_start,
            best_value=s.best_trial.value if s.best_trial else None,
            objective=meta.get("objective"),seed=meta.get("seed"),candidates=meta.get("candidates"),
            validation_start=meta.get("validation_start",0)+1,validation_end=meta.get("validation_end"),
            config=meta.get("config"),history=meta.get("history")))
    return pd.DataFrame(records)
