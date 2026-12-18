"""Catálogo local. Arquivos importados nunca escolhem caminhos de escrita."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import re

import pandas as pd
import yaml

from .backtesting import ALGORITHM
from .features import GROUPS
from .scoring import ScoringEngine, weights

DESCRIPTION = {
    "random_baseline":"Seleção uniforme sem filtros. Referência de comparação.",
    "filtered_random":"Seleção uniforme entre candidatas aprovadas.",
    "original_weights":"Seis grupos com os pesos experimentais originais.",
    "equal_weights":"Mesma contribuição máxima para cada grupo.",
    "conservative":"Metade do peso na frequência histórica.",
    "regularized_marginal":"Soma das log-odds marginais regularizadas.",
}
LABELS = ("Frequência histórica","Frequência recente","Atrasos","Repetições","Correlações","Estrutura")


def validate_strategy(data):
    if not isinstance(data,dict) or data.get("version",ALGORITHM)!=ALGORITHM:
        raise ValueError("Formato de estratégia incompatível")
    weights(data.get("weights",[]))
    nested = data.get("config",{})
    if not isinstance(nested,dict):
        raise ValueError("Configuração inválida")
    for key in ("scoring","filters","backtesting","structural","analysis"):
        if key in nested and not isinstance(nested[key],dict):
            raise ValueError(f"Configuração inválida em {key}")
    return data


class Strategies:
    def __init__(self,config,root="data/processed"):
        self.base = config
        self.root = Path(root)
        self.items = {}
        for mode in ("FAST","STANDARD"):
            file = self.root/"optimization"/mode/"best_strategy.yaml"
            if file.exists():
                self.items["optimized_"+mode] = file
        for f in (self.root/"strategies").glob("*.yaml"):
            self.items[f.stem] = f

    def names(self):
        return list(self.base["scoring"]["strategies"])+list(self.items)

    def save(self,name,data):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}",name) or name in self.names():
            raise ValueError("Escolha um identificador novo, sem espaços")
        validate_strategy(data)
        dest = self.root/"strategies"/(name+".yaml")
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.open("x",encoding="utf8") as f:
            yaml.safe_dump(data,f,allow_unicode=True,sort_keys=False)
        self.items[name] = dest

    def resolve(self,name,custom=None):
        if name not in self.names():
            raise ValueError("Estratégia não cadastrada")
        config = deepcopy(self.base)
        if name in self.items:
            item = validate_strategy(yaml.safe_load(self.items[name].read_text()))
            source = item.get("config",{})
            for section in ("filters","structural","analysis"):
                if section in source:
                    config[section] = source[section]
            for section,fields in {"scoring":("normalization","regularization","window_weights",
                 "ema_span","repetition_lags","internal_weights","directions","enabled","diversification","ranking"),
                 "backtesting":("window","rolling_size")}.items():
                for key in fields:
                    if key in source.get(section,{}):
                        config[section][key] = source[section][key]
            config["scoring"]["strategies"][name] = {"weights":item["weights"]}
        if custom is not None:
            config["scoring"]["strategies"][name] = {"weights":weights(custom).tolist()}
        return config

    def describe(self,name):
        config = self.resolve(name)
        engine = ScoringEngine(config,name)
        w = engine.strategy_weights(name)
        return dict(nome=name,descricao=DESCRIPTION.get(name,"Índice experimental com os pesos indicados."),
            origem=str(self.items.get(name,"config.yaml")),pesos=w,
            features={"log_odds":{"log_odds":1.}} if "log_odds" in w else {g:config["scoring"]["internal_weights"][g] for g in GROUPS
                      if w.get(g) and config["scoring"]["enabled"][g]},
            filtros=config["filters"] if engine.filtered(name) else {},
            evidencia="Referência uniforme" if name=="random_baseline" else "Experimental, sem superioridade demonstrada")

    def evidence(self,name):
        if name in self.items and not name.startswith("optimized_"):
            return pd.DataFrame()
        frames = []
        for mode in ("FAST","STANDARD"):
            key = "optimized" if name=="optimized_"+mode else name
            f = self.root/"optimization"/mode/"backtesting_statistical_tests.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            d = df[(df.estrategia==key)&(df.metrica=="media")]
            frames.append(d.assign(modo=mode,arquivo_atualizado=datetime.fromtimestamp(f.stat().st_mtime)))
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
