"""Geração local reproduzível. Um índice maior não implica chance maior."""
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtesting import ALGORITHM
from .combinations import load_universe, mask_to_combination, UNIVERSE, uniform_sample
from .data_updater import checked, now, fingerprint
from .distributions import extract_features
from .prediction_registry import serialize
from .scoring import ScoringEngine, diversify
from .statistics import build_binary_matrix
from .strategies import Strategies


def distinct_sample(size, seed):
    """Primeiras máscaras distintas de sorteios uniformes, em ordem de chegada."""
    if not 1 <= size <= 10000:
        raise ValueError("A amostra direta deve conter de 1 a 10.000 jogos")
    rng = np.random.default_rng(seed)
    found = {}
    while len(found) < size:
        found.update(dict.fromkeys(uniform_sample(size-len(found), rng)))
    return np.fromiter(found, dtype=np.uint32)


class Predictor:
    def __init__(self,config,df=None,universe=None,root="data/processed"):
        self.catalog = Strategies(config,root)
        self.df = checked(config["data"]["path"]) if df is None else df
        from .validator import validate_draws
        self.validation = validate_draws(self.df)
        if not self.validation["valid"]:
            raise ValueError("Histórico inválido")
        self.universe = universe

    def generate(self,strategy="random_baseline",k=10,seed=42,sample=None,window=None,
                 custom=None,filters=None,diversification=None,*,direct=False):
        start = perf_counter()
        if k<1 or seed<0:
            raise ValueError("Quantidade ou semente inválida")
        cfg = self.catalog.resolve(strategy,custom)
        if custom is not None:
            if strategy in ("random_baseline","filtered_random"):
                raise ValueError("Use uma estratégia ponderada para personalizar pesos")
            cfg["scoring"]["strategies"]["custom"] = cfg["scoring"]["strategies"][strategy]
            strategy = "custom"
        if filters is not None:
            cfg["filters"] = filters
        b = cfg["backtesting"]
        if window is None and b["window"]=="rolling":
            window = b["rolling_size"]
        if window is not None and not 2<=window<=len(self.df):
            raise ValueError("Janela histórica inválida")
        history = self.df.tail(window or len(self.df))
        s = cfg["scoring"]
        s["seed"] = seed
        if diversification is not None:
            s["diversification"].update(diversification)
        opts = s["diversification"]
        opts["count"] = k
        if strategy=="random_baseline" and opts["enabled"]:
            raise ValueError("A referência uniforme não aplica diversificação")
        engine = ScoringEngine(cfg,strategy).fit(build_binary_matrix(history))
        draw,control = np.random.SeedSequence(seed).spawn(2)
        if direct:
            if sample is None or not k <= sample <= 10000:
                raise ValueError("Amostra incompatível com K ou com o limite da sessão")
            pool = distinct_sample(sample, draw)
        else:
            universe = self.universe if self.universe is not None else load_universe(**cfg["combinations"]["cache"])
            if sample is not None and not k<=sample<=len(universe):
                raise ValueError("Amostra incompatível com K")
            pool = np.random.default_rng(draw).choice(universe,sample,replace=False) if sample else universe
        masks,scores = engine.rank(pool,k=max(k,opts["pool"]) if opts["enabled"] else k)
        if len(masks)<k:
            raise ValueError("Os filtros deixaram menos de K candidatas")
        if opts["enabled"]:
            if s["ranking"]["ascending"]:
                raise ValueError("Diversificação exige ordem decrescente")
            picks = diversify(masks,scores,opts)
            if len(picks)!=k:
                raise ValueError("As restrições de diversidade impedem selecionar K jogos")
        else:
            picks = list(enumerate(scores))
        control_masks = distinct_sample(k,control) if direct else np.random.default_rng(control).choice(universe,k,replace=False)
        ids = masks[[i for i,_ in picks]]
        structs = extract_features(ids,bitmask=True,groups=cfg["structural"]["groups"])
        # O ranking já está disponível. Evita recontar milhões de posições por explicação.
        approved = len(engine.last[0])
        engine.last = None
        games = []
        for j,(i,adjusted) in enumerate(picks):
            game = engine.explain(masks[i])
            if not np.isclose(game["score"],scores[i],atol=1e-10):
                raise ValueError("Explicação incompatível com a pontuação")
            game.update(position=i+1,penalized=float(adjusted),structure=structs.iloc[j].to_dict(),
                        cutoff=len(self.df))
            game["raw"] = {key:v if np.isfinite(v) else None for key,v in game["raw"].items()}
            games.append(game)
        baseline = [dict(mask=int(m),numbers=mask_to_combination(m).tolist()) for m in control_masks]
        return dict(id=uuid4().hex,generated=now(),cutoff=len(self.df),target=len(self.df)+1,
            history=fingerprint(self.df),fit_history=fingerprint(history),window=len(history),
            strategy=strategy,weights=engine.strategy_weights(strategy),features=engine.internal,
            filters=engine.pipeline.settings,seed=seed,version=ALGORITHM,candidates=len(pool),
            approved=approved,ranking="amostral" if sample else "completo",k=k,games=games,
            baseline=baseline,baseline_method="SeedSequence.spawn(2)[1], sem reposição",
            direct_sample=direct,
            config=cfg,seconds=perf_counter()-start)


def games_frame(record):
    rows = []
    ev = record.get("evaluation",{})
    for kind in ["games","baseline"]:
        for index,g in enumerate(record[kind]):
            rows.append(dict(id=record["id"],corte=record["cutoff"],alvo=record["target"],
                estrategia=record["strategy"],versao=record["version"],carteira=kind,
                ordem=index+1,bitmask=g["mask"],dezenas=" ".join(f"{i:02}" for i in g["numbers"]),
                score=g.get("score"),penalizado=g.get("penalized"),posicao=g.get("position"),
                contribuicoes=serialize(g.get("contributions",{})),
                acertos=ev[kind]["hits"][index] if ev else None))
    return pd.DataFrame(rows)


def export(record,directory="data/processed/exports"):
    dest = Path(directory)/record["id"]
    dest.mkdir(parents=True,exist_ok=False)
    games_frame(record).to_csv(dest/"jogos.csv",index=False)
    (dest/"execucao.json").write_text(serialize(record),encoding="utf8")
    return dest
