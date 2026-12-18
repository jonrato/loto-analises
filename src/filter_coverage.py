"""Cobertura preliminar walk-forward. Nenhuma avaliação de scores."""
import json

import numpy as np
import pandas as pd

from .combinations import uniform_sample, validate_masks, UNIVERSE
from .filters import FeatureBatch, fit_pipeline, HISTORY


def coverage(history,contests,config,options):
    history = validate_masks(history)
    active = {n:r for n,r in config.get("limits",{}).items() if r.get("enabled")}
    adaptive = any(r.get("mode")=="adaptive" for r in active.values())
    start = options["min_history"] if adaptive else 0
    if "repeticoes" in active:
        start = max(start,2 if active["repeticoes"].get("mode")=="adaptive" else 1)
    if start>=len(history) or (adaptive and start<1):
        raise ValueError("Histórico insuficiente para cobertura")
    sample_needed = bool(active or config.get("include_numbers") or config.get("exclude_numbers"))
    if sample_needed:
        if options["sample_size"]<1:
            raise ValueError("Amostra vazia")
        sample = FeatureBatch(uniform_sample(options["sample_size"],options["seed"]))
        free = np.ones(len(sample.masks),dtype=bool)
        for m in history[:start]:
            free &= sample.masks!=m
    static = FeatureBatch(history)
    rows = []
    for t in range(start,len(history)):
        # Apenas atributos estáticos podem ser pré-calculados. O ajuste fatia [0,t).
        pipe = fit_pipeline(history,config,t,features=static)
        rejected = []
        joint = np.ones_like(free) if sample_needed else None
        row = dict(concurso=contests[t],anteriores=t,
                   configuracao=json.dumps(pipe.settings,sort_keys=True))
        exact = 1.
        for key in pipe.enabled:
            accepted = bool(pipe.evaluate(static,key,slice(t,t+1))[0])
            if not accepted:
                rejected.append(key)
            row["aceita_"+key] = accepted
            if key==HISTORY:
                exact = 1-pipe.settings[key]["distintas"]/UNIVERSE
                row["fracao_"+key] = exact
                if sample_needed:
                    joint &= free
            else:
                ok = pipe.evaluate(sample,key)
                joint &= ok
                row["fracao_"+key] = ok.mean()
        row.update(aceita_conjunto=not rejected,rejeitada_por=",".join(rejected),
                   fracao_conjunto=joint.mean() if sample_needed else exact)
        rows.append(row)
        if sample_needed:
            free &= sample.masks!=history[t]
    frame = pd.DataFrame(rows)
    summary = []
    for key in [*pipe.enabled,"conjunto"]:
        obs = frame["aceita_"+key].mean()
        expected = frame["fracao_"+key].mean()
        estimated = sample_needed and key!=HISTORY
        summary.append(dict(filtro=key,elegiveis=len(rows),aprovadas=frame["aceita_"+key].sum(),
            cobertura=obs,fracao_preservada=expected,diferenca_pp=100*(obs-expected),
            metodo="amostra uniforme" if estimated else "exato",
            amostra=options["sample_size"] if estimated else 0,
            seed=options["seed"] if estimated else None))
    return frame,pd.DataFrame(summary)
