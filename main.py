import argparse
import json
from src.local_cli import ACTIONS, local_command

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.delay_inference import analyze_delays, write_summary
from src.visualizations import plot_delay_inference
from src.repetitions import analyze_repetitions
from src.correlations import analyze_correlations
from src.association_report import write_association_report
from src.visualizations import plot_associations, plot_structures
from src.structural_analysis import analyze_structures, write_structural_report
from src.loader import load_draws
from src.combination_engine import run_engine
from src.scoring_analysis import run_scoring
from src.validator import validate_draws

from src.statistics import (
    build_binary_matrix,
    calculate_all_frequencies,
    build_frequency_summary,
    calculate_rolling_frequency,
)

from src.randomness import (
    binomial_tests,
    uniformity_test,
    monte_carlo_uniformity,
    annual_frequency,
    autocorrelation_analysis,
    runs_test,
    persistence_analysis,
    permutation_persistence_test,
)

from src.visualizations import (
    plot_monte_carlo,
    plot_annual_heatmap,
    plot_autocorrelation,
    plot_permutation_persistence,
)

from src.delays import (
    build_delay_matrix,
    calculate_current_delays,
    calculate_delay_statistics,
    build_delay_distribution,
)

from src.visualizations import (
    plot_current_delays,
    plot_delay_distribution,
)


# ==========================================
# BLOCO 3 — ANÁLISE DE FREQUÊNCIAS
# ==========================================

def run_frequency_analysis(
    matrix,
    df,
    config,
    output,
):

    windows = config["analysis"]["frequency_windows"]

    frequencies = calculate_all_frequencies(
        matrix,
        windows,
    )

    summary = build_frequency_summary(
        frequencies,
    )

    summary.to_csv(
        output / "frequency_summary.csv",
        index=False,
    )

    for name, result in frequencies.items():

        result = result.sort_values(
            "frequencia_absoluta",
            ascending=False,
        )

        result.to_csv(
            output / f"frequency_{name}.csv",
            index=False,
        )

        print("\n" + "=" * 60)
        print(f"FREQUÊNCIAS — {name.upper()}")
        print("=" * 60)

        print(
            result[[
                "dezena",
                "frequencia_absoluta",
                "frequencia_relativa",
                "z_score",
            ]].round(4).to_string(index=False)
        )

    for window in windows:

        rolling = calculate_rolling_frequency(
            matrix,
            window,
        )

        rolling.insert(
            0,
            "concurso",
            df["concurso"],
        )

        rolling.to_csv(
            output / f"rolling_{window}.csv",
            index=False,
        )

    print("\nAnálise de frequências concluída!")


# ==========================================
# BLOCO 3.1 — ANÁLISE DE ALEATORIEDADE
# ==========================================

def run_randomness_analysis(
    matrix,
    df,
    config,
    output,
):

    settings = config["randomness"]
    alpha = settings["significance_level"]

    reports = Path("reports")
    reports.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("ANÁLISE DE ALEATORIEDADE")
    print("=" * 60)

    # ------------------------------------------
    # 1. Testes binomiais e uniformidade global
    # ------------------------------------------

    windows = config["analysis"]["frequency_windows"]

    subsets = {
        "historical": matrix,
    }

    for window in windows:

        if window <= len(matrix):
            subsets[f"last_{window}"] = matrix[-window:]

    global_results = []
    individual_results = []

    for name, subset in subsets.items():

        result = uniformity_test(subset)
        result["window"] = name

        global_results.append(result)

        individual = binomial_tests(subset)
        individual["window"] = name

        individual_results.append(individual)

    global_df = pd.DataFrame(global_results)

    global_df["p_adjusted"] = np.minimum(
        global_df["p_value"] * len(subsets),
        1.0,
    )

    global_df["significant_adjusted"] = (
        global_df["p_adjusted"] < alpha
    )

    global_df.to_csv(
        output / "uniformity_tests.csv",
        index=False,
    )

    print("\nTESTES GLOBAIS DE UNIFORMIDADE")

    print(
        global_df
        .round(6)
        .to_string(index=False)
    )

    individual_df = pd.concat(
        individual_results,
        ignore_index=True,
    )

    individual_df["p_adjusted_global"] = np.minimum(
        individual_df["p_value"] * len(individual_df),
        1.0,
    )

    individual_df["significant_global"] = (
        individual_df["p_adjusted_global"] < alpha
    )

    individual_df = individual_df.sort_values(
        "p_value",
    )

    individual_df.to_csv(
        output / "binomial_tests.csv",
        index=False,
    )

    print("\n10 MENORES P-VALUES INDIVIDUAIS")

    print(
        individual_df[[
            "dezena",
            "window",
            "frequencia",
            "p_value",
            "p_adjusted_global",
        ]].head(10).round(6).to_string(index=False)
    )

    # ------------------------------------------
    # 2. Simulação de Monte Carlo
    # ------------------------------------------

    mc_report, simulated = monte_carlo_uniformity(
        matrix,
        simulations=settings["monte_carlo_simulations"],
        seed=settings["random_seed"],
    )

    print("\nMONTE CARLO")

    for key, value in mc_report.items():
        print(f"{key}: {value}")

    # Mantém os resultados de diferentes quantidades
    # de simulações em arquivos separados.

    simulation_count = settings["monte_carlo_simulations"]

    pd.DataFrame([mc_report]).to_csv(
        output / f"monte_carlo_report_{simulation_count}.csv",
        index=False,
    )

    np.save(
        output / f"monte_carlo_simulated_{simulation_count}.npy",
        simulated,
    )

    plot_monte_carlo(
        simulated,
        mc_report["observed_statistic"],
        reports / f"monte_carlo_{simulation_count}.png",
    )

    # ------------------------------------------
    # 3. Frequências anuais
    # ------------------------------------------

    annual = annual_frequency(
        matrix,
        df["data"],
    )

    annual.to_csv(
        output / "annual_frequency.csv",
        index=False,
    )

    plot_annual_heatmap(
        annual,
        reports / "annual_heatmap.png",
    )

    # ------------------------------------------
    # 4. Autocorrelação temporal
    # ------------------------------------------

    autocorrelation = autocorrelation_analysis(
        matrix,
        max_lag=settings["max_autocorrelation_lag"],
    )

    autocorrelation.to_csv(
        output / "autocorrelation.csv",
        index=False,
    )

    plot_autocorrelation(
        autocorrelation,
        reports / "autocorrelation.png",
    )

    # ------------------------------------------
    # 5. Runs test
    # ------------------------------------------

    runs = runs_test(matrix)

    runs["significant"] = (
        runs["p_adjusted"] < alpha
    )

    runs.to_csv(
        output / "runs_test.csv",
        index=False,
    )

    print("\nRUNS TEST")

    print(
        runs
        .round(6)
        .to_string(index=False)
    )

    # ------------------------------------------
    # 6. Persistência temporal
    # ------------------------------------------

    persistence = persistence_analysis(
        matrix,
        settings["persistence_windows"],
    )

    persistence.to_csv(
        output / "persistence.csv",
        index=False,
    )

    print("\nPERSISTÊNCIA TEMPORAL")

    print(
        persistence
        .round(6)
        .to_string(index=False)
    )

    # ------------------------------------------
    # 7. Teste de permutação temporal
    # Bloco 3.2
    # ------------------------------------------

    permutation_report, permutation_simulated = (
        permutation_persistence_test(
            matrix,
            windows=settings["persistence_windows"],
            simulations=settings["permutation_simulations"],
            seed=settings["random_seed"],
            alpha=alpha,
        )
    )

    permutation_report.to_csv(
        output / "permutation_persistence.csv",
        index=False,
    )

    np.save(
        output / "permutation_simulated.npy",
        permutation_simulated,
    )

    plot_permutation_persistence(
        permutation_report,
        permutation_simulated,
        reports / "permutation_persistence.png",
    )

    print("\nTESTE DE PERMUTAÇÃO TEMPORAL")

    print(
        permutation_report
        .round(6)
        .to_string(index=False)
    )

    print("\nAnálise de aleatoriedade concluída!")


# ==========================================
# BLOCO 4 — ANÁLISE DE ATRASOS
# ==========================================

def run_delay_analysis(
    matrix,
    df,
    config,
    output,
):

    reports = Path("reports")
    reports.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 60)
    print("ANÁLISE DE ATRASOS")
    print("=" * 60)

    # 1. Matriz histórica de atrasos

    delay_matrix = build_delay_matrix(
        matrix
    )

    delay_history = pd.DataFrame(
        delay_matrix,
        columns=np.arange(1, 26),
    )

    delay_history.insert(
        0,
        "concurso",
        df["concurso"],
    )

    delay_history.to_csv(
        output / "delay_history.csv",
        index=False,
    )

    np.save(
        output / "delay_matrix.npy",
        delay_matrix,
    )

    # 2. Atrasos atuais

    current = calculate_current_delays(
        delay_matrix
    )

    current = current.sort_values(
        "atraso_atual",
        ascending=False,
    )

    current.to_csv(
        output / "current_delays.csv",
        index=False,
    )

    print("\nATRASOS ATUAIS")

    print(
        current.to_string(index=False)
    )

    # 3. Estatísticas históricas

    statistics = calculate_delay_statistics(
        matrix,
        delay_matrix,
    )

    statistics.to_csv(
        output / "delay_statistics.csv",
        index=False,
    )

    print("\nESTATÍSTICAS HISTÓRICAS")

    print(
        statistics[[
            "dezena",
            "frequencia_historica",
            "atraso_atual",
            "atraso_medio",
            "atraso_maximo_completo",
            "atraso_desvio_padrao",
            "media_teorica_individual",
            "atraso_relativo",
            "atraso_z_score",
        ]]
        .sort_values(
            "atraso_atual",
            ascending=False,
        )
        .round(4)
        .to_string(index=False)
    )

    # 4. Distribuição dos atrasos

    distribution = build_delay_distribution(
        matrix
    )

    distribution.to_csv(
        output / "delay_distribution.csv",
        index=False,
    )

    # 5. Gráficos

    plot_current_delays(
        statistics,
        reports / "current_delays.png",
    )

    plot_delay_distribution(
        distribution,
        reports / "delay_distribution.png",
    )

    settings = config["delays"]
    tables = analyze_delays(matrix, delay_matrix, settings)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    plot_delay_inference(tables, reports, settings["significance_level"])
    write_summary(tables, settings, len(matrix), reports / "delay_analysis_summary.md")

    # 6. Resumo geral

    print("\nRESUMO GERAL")

    print(
        "Atraso médio entre dezenas:",
        round(
            statistics["atraso_medio"].mean(),
            6,
        ),
    )

    print(
        "Atraso médio teórico:",
        round(2 / 3, 6),
    )

    print(
        "Maior atraso completo:",
        statistics[
            "atraso_maximo_completo"
        ].max(),
    )

    print(
        "Maior atraso atual:",
        statistics["atraso_atual"].max(),
    )

    print(
        "\nAnálise de atrasos concluída!"
    )


# ==========================================
# FUNÇÃO PRINCIPAL
# ==========================================

def main(block="all", strategy=None, args=None):

    # Carregar configurações

    with open("config.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # ------------------------------------------
    if block in ACTIONS:
        return local_command(args, config)

    # Bloco 2 — Carregamento e validação
    # ------------------------------------------

    df = load_draws(
        config["data"]["path"],
    )

    report = validate_draws(df)

    print("=" * 60)
    print("LOTOFÁCIL — VALIDAÇÃO DO HISTÓRICO")
    print("=" * 60)

    for key, value in report.items():
        print(f"{key}: {value}")

    if not report["valid"]:
        raise ValueError(
            "O histórico contém inconsistências."
        )

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    if block in ("9","backtest","bt-compare","ablation","optimize","final","robustness","bt-benchmarks","studies"):
        from src.walk_forward import run_walk
        b = config["backtesting"]
        if args:
            for key in ("mode","start","end","k","random_seed"):
                if getattr(args,key) is not None:
                    b[key] = getattr(args,key)
            if args.trials is not None:
                b["modes"][b["mode"]]["trials"] = args.trials
            if args.study:
                b["optimization"]["study"] = args.study
        return run_walk(block,build_binary_matrix(df),df.data.to_numpy(),config,output,
                        strategy.split(",") if strategy else None,args.ablation_draws if args else None)


    # Um bloco isolado não deve mudar o corte atribuído aos demais relatórios.
    from src.backtesting import ALGORITHM
    index = output / "report_cuts.json"
    cuts = json.loads(index.read_text()) if index.exists() else {}
    prior = {p.name:p.stat().st_mtime_ns for p in output.glob("*.csv")}
    if not index.exists() and (output/"draws.csv").exists():
        previous = len(pd.read_csv(output/"draws.csv",usecols=["concurso"]))
        cuts = {name:dict(corte=previous,versao=ALGORITHM) for name in prior}

    df.to_csv(
        output / "draws.csv",
        index=False,
    )

    # ------------------------------------------
    # Construção da matriz binária
    # ------------------------------------------

    matrix = build_binary_matrix(df)

    print("\nDimensão da matriz:", matrix.shape)

    if not (matrix.sum(axis=1) == 15).all():
        raise ValueError(
            "A matriz contém concursos inválidos."
        )

    # ------------------------------------------
    if block in ("all", "frequency"):
        run_frequency_analysis(matrix, df, config, output)
    if block in ("all", "randomness"):
        run_randomness_analysis(matrix, df, config, output)
    if block in ("all", "delays", "4"):
        run_delay_analysis(matrix, df, config, output)

    # ------------------------------------------
    # Bloco 5
    if block in ("all", "5", "repetitions", "correlations"):
        cfg = config["associations"]
        tables = {}
        if block != "correlations":
            tables.update(analyze_repetitions(matrix, df["concurso"],
                                              config["analysis"]["frequency_windows"], cfg))
        if block != "repetitions":
            tables.update(analyze_correlations(matrix, cfg))
        reports = Path("reports")
        reports.mkdir(exist_ok=True)
        for name, table in tables.items():
            table.to_csv(output / f"{name}.csv", index=False)
        plot_associations(tables, reports)
        write_association_report(tables, cfg, df["concurso"],
                                 reports / "repetition_correlation_summary.md")

    # Bloco 6
    if block in ("all", "6", "structural"):
        cfg = config["structural"]
        tables = analyze_structures(matrix, df["concurso"],
                                    config["analysis"]["frequency_windows"], cfg)
        reports = Path("reports")
        reports.mkdir(exist_ok=True)
        for name, table in tables.items():
            table.to_csv(output / f"{name}.csv", index=False)
        plot_structures(tables, reports)
        write_structural_report(tables, cfg, reports / "structural_analysis_summary.md")

    # Bloco 7
    if block in ("all", "7", "engine", "universe", "filters", "coverage", "benchmarks"):
        run_engine(block, matrix, df["concurso"], config, output)

    if block in ("all", "8", "features", "scoring", "ranking", "compare", "score-benchmarks"):
        run_scoring(block, matrix, config, output, strategy)

    if block=="all":
        from src.walk_forward import run_walk
        run_walk(block,matrix,df.data.to_numpy(),config,output)

    for file in output.glob("*.csv"):
        if prior.get(file.name)!=file.stat().st_mtime_ns:
            cuts[file.name] = dict(corte=len(df),versao=ALGORITHM)
    index.write_text(json.dumps(cuts,ensure_ascii=False,indent=2))

    # Finalização
    # ------------------------------------------

    print("\n" + "=" * 60)
    print("ANÁLISES SELECIONADAS CONCLUÍDAS COM SUCESSO")
    print("=" * 60)

    print(f"Dados processados: {output}")
    print("Gráficos gerados: reports/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Laboratório local Lotofácil",
        epilog="Exemplos: --block validate | --block update --xlsx arquivo.xlsx | "
               "--block register --strategy original_weights --k 10 | --block history --target 3858")
    parser.add_argument("--block", choices=["all", "frequency", "randomness", "delays", "4", "5", "repetitions", "correlations", "6", "structural", "7", "engine", "universe", "filters", "coverage", "benchmarks", "8", "features", "scoring", "ranking", "compare", "score-benchmarks","9","backtest","bt-compare","ablation","optimize","final","robustness","bt-benchmarks","studies",*ACTIONS],
                        default="all", help="Executar apenas o bloco selecionado")
    parser.add_argument("--strategy", help="Nome da estratégia em scoring.strategies")
    parser.add_argument("--strategies",dest="strategy",help="Estratégias separadas por vírgulas")
    parser.add_argument("--mode",type=str.upper,choices=["FAST","STANDARD","FULL"])
    parser.add_argument("--seed",dest="random_seed",type=int)
    parser.add_argument("--study")
    parser.add_argument("--ablation-draws",type=int)
    for option in ("start","end","k","trials"):
        parser.add_argument("--"+option,type=int)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--xlsx",help="Planilha oficial completa para atualização")
    source.add_argument("--download",action="store_true",help="Solicitar planilha à CAIXA")
    parser.add_argument("--sample",type=int,help="Tamanho da amostra, padrão universo completo")
    parser.add_argument("--window",type=int,help="Últimos concursos para o ajuste")
    parser.add_argument("--weights",nargs=6,type=float,help="Seis pesos somando 1")
    parser.add_argument("--filters",help="Configuração JSON do pipeline")
    parser.add_argument("--diversify",help="Opções de diversificação em JSON")
    parser.add_argument("--register",action="store_true",help="Registrar geração no SQLite")
    parser.add_argument("--target",type=int,help="Concurso-alvo do histórico experimental")
    parser.add_argument("--status",help="Filtrar situação no registro")
    parser.add_argument("--output",help="Arquivo JSON novo ou diretório para exportar a geração")
    args = parser.parse_args()
    main(args.block, args.strategy, args)
