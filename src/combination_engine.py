"""Execução e diagnóstico do bloco de combinações."""
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from .combinations import (UNIVERSE, batches, binary_to_masks, masks_to_binary, bit_count,
                           generate_universe, load_universe, validate_universe)
from .filters import fit_pipeline, HISTORY, LIMITS, FeatureBatch
from .filter_coverage import coverage
from .visualizations import plot_engine


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024)


def benchmarks(universe,history,cfg):
    size = cfg["batch_size"]
    records = []

    def measure(name,fn,n=UNIVERSE):
        start = perf_counter()
        fn()
        elapsed = perf_counter()-start
        records.append(dict(operacao=name,segundos=elapsed,mascaras=n,
                            por_segundo=n/elapsed,pico_processo_mib=peak_mib()))

    def scan(fn):
        for x in batches(universe,size):
            fn(x)

    def structural(x):
        shared = FeatureBatch(x)
        passed = np.ones(len(x),dtype=bool)
        for name,(low,high) in LIMITS.items():
            v = shared.values(name,history[-1])
            ok = (v>=low)&(v<=high)
            passed &= ok.all(1) if ok.ndim>1 else ok
        if not passed.all():
            raise ValueError("Feature fora do suporte físico")

    measure("geração",lambda:generate_universe(size))
    measure("cache validado",lambda:load_universe(cfg["cache"]["directory"],
            mmap=cfg["cache"]["mmap"],batch_size=size))
    measure("conversão ida e volta",lambda:scan(lambda x:binary_to_masks(masks_to_binary(x))))
    measure("contagem de bits",lambda:scan(bit_count))
    pipe = fit_pipeline(history,{HISTORY:True})
    measure("exclusão histórica",lambda:scan(pipe.mask))
    measure("13 limites estruturais",lambda:scan(structural))
    measure("validação em lotes",lambda:validate_universe(universe,size))
    return pd.DataFrame(records)


def audit(universe,history,config,cfg,output):
    pipeline = fit_pipeline(history,config)
    size = cfg["batch_size"]
    accepted = []
    for chunk in pipeline.approved_batches(universe,size):
        if cfg["save_approved"]:
            accepted.append(chunk)
    if cfg["save_approved"]:
        np.save(output/"approved_combinations.npy",
                np.concatenate(accepted) if accepted else np.empty(0,dtype=np.uint32))
    if pipeline.empty_at:
        print(f"Nenhum candidato restante após {pipeline.empty_at}. Ordem: {pipeline.enabled}")
    report = pipeline.stats
    impact = report.iloc[:0].copy()
    if cfg["audit"]["individual"]:
        for _ in pipeline.approved_batches(universe,size,individual=True):
            pass
        impact = pipeline.stats
    return report,impact


def write_report(tables,path,cfg):
    u = tables["combination_universe_summary"].iloc[0]
    lines = ["# Motor de combinações e filtros","",
        f"O universo tem {u.universo} máscaras uint32 ({u.mib:.3f} MiB de dados). "
        f"A enumeração combina metades de 12 e 13 bits, ordena o resultado e processa lotes de "
        f"{cfg['batch_size']}. O bit zero representa 01. SHA-256, formato, cardinalidade e ordem "
        "estrita validam o NPY antes da reutilização. O mapeamento de leitura evita copiar o arquivo.",
        "",f"O histórico contém {u.concursos} concursos, {u.distintas} combinações distintas e "
        f"{u.duplicadas} repetições. O pico residente do processo até a medição foi {u.pico_mib:.1f} MiB."]
    if "filter_pipeline_report" in tables:
        report,isolated = tables["filter_pipeline_report"],tables["filter_individual_impact"]
        lines.extend(["","## Impacto dos filtros","",
            "Cada regra devolve uma máscara de aprovação. Limites fixos são inclusivos. Em modo "
            "adaptativo usamos quantis lineares com piso inferior e teto superior, por posição "
            "nas linhas e colunas. A janela usa os últimos concursos disponíveis e repetições "
            "internas a essa janela. Limites e motivos de rejeição ficam nos CSVs.",
            "", "| Regra | Entrada | Remoções | Remoções isoladas | Restantes | Tempo (s) |",
            "|---|---:|---:|---:|---:|---:|"])
        for r in report.itertuples():
            alone = isolated.loc[isolated.filtro==r.filtro,"removidas"]
            lines.append(f"| {r.filtro} | {r.recebidas} | {r.removidas} | "
                         f"{alone.iloc[0] if len(alone) else '—'} | {r.aprovadas} | {r.segundos:.5f} |")
        lines.append(f"\nRestaram {u.candidatos} candidatos. A remoção acumulada foi {100*(1-u.candidatos/u.universo):.6f}%.")
        if not u.candidatos:
            lines.append(f"Nenhum candidato sobreviveu à etapa {report.loc[report.aprovadas==0,'filtro'].iloc[0]}.")
    if "filter_coverage_summary" in tables:
        lines.extend(["","## Cobertura preliminar","",
            "Para cada alvo usamos apenas concursos anteriores. A fração preservada é a média "
            "das frações em cada data. Para regras adicionais reutilizamos a mesma amostra uniforme "
            "com semente fixa, sujeita a erro amostral correlacionado entre datas."])
        for r in tables["filter_coverage_summary"].itertuples():
            lines.append(f"\n- {r.filtro} aprovou {r.aprovadas}/{r.elegiveis} ({r.cobertura:.6%}). "
                         f"Fração preservada {r.fracao_preservada:.6%} ({r.metodo}), diferença {r.diferenca_pp:+.6f} p.p.")
    if "combination_benchmarks" in tables:
        lines.extend(["","## Desempenho","",
            "Tempos locais de uma execução. A geração exclui escrita em disco. O cache inclui "
            "verificação e pode estar aquecido. A memória é o máximo residente acumulado do processo. "
            "O ensaio estrutural usa todo o suporte físico e não restringe a seleção real.",""])
        for r in tables["combination_benchmarks"].itertuples():
            lines.append(f"- {r.operacao} em {r.segundos:.5f} s, pico de {r.pico_processo_mib:.1f} MiB.")
    lines.extend(["","## Limitações e reprodução","",
        "A exclusão histórica é experimental. Sob independência uniforme, cada combinação já sorteada "
        "mantém a mesma chance individual de qualquer outra. Cobertura histórica não demonstra ganho "
        "preditivo. Regras redundantes podem remover zero após etapas anteriores. O ajuste temporal "
        "precisa ser refeito em cada corte. Nenhum score é atribuído pelo motor.","",
        "```sh", *[f".venv/bin/python main.py --block {b}" for b in ("7","universe","filters","coverage","benchmarks")],
        "```",""])
    path.write_text("\n".join(lines),encoding="utf8")


def run_engine(block,matrix,contests,config,output):
    cfg = config["combinations"]
    full = block in ("all","7","engine")
    history = binary_to_masks(matrix)
    cache = cfg["cache"]
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    start = perf_counter()
    universe = load_universe(**cache,batch_size=cfg["batch_size"])
    elapsed = perf_counter()-start
    unique = len(np.unique(history))
    tables = {}
    candidates = None
    if full or block=="filters":
        report,individual = audit(universe,history,config["filters"],cfg,output)
        tables.update(filter_pipeline_report=report,filter_individual_impact=individual)
        candidates = int(report.aprovadas.iloc[-1]) if len(report) else len(universe)
    if block=="coverage" or (full and cfg["coverage"]["enabled"]):
        detail,summary = coverage(history,np.asarray(contests),config["filters"],cfg["coverage"])
        tables.update(filter_coverage_history=detail,filter_coverage_summary=summary)
    if block=="benchmarks" or (full and cfg["benchmarks"]["enabled"]):
        tables["combination_benchmarks"] = benchmarks(universe,history,cfg)
    tables["combination_universe_summary"] = pd.DataFrame([dict(universo=len(universe),
        dtype=str(universe.dtype),mib=universe.nbytes/2**20,concursos=len(history),distintas=unique,
        duplicadas=len(history)-unique,candidatos=candidates,preparo_segundos=elapsed,pico_mib=peak_mib())])
    for name,t in tables.items():
        t.to_csv(output/(name+".csv"),index=False)
    plot_engine(tables,reports)
    write_report(tables,reports/"combination_engine_summary.md",cfg)
    print(tables["combination_universe_summary"].to_string(index=False))
