
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def plot_monte_carlo(
    simulated,
    observed,
    output,
):

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(
        simulated,
        bins=40,
        density=True,
        alpha=0.7,
        label="Históricos simulados",
    )

    ax.axvline(
        observed,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Histórico real: Q={observed:.2f}",
    )

    ax.set_title(
        "Monte Carlo — Uniformidade das frequências"
    )

    ax.set_xlabel("Estatística Q")
    ax.set_ylabel("Densidade")
    ax.legend()

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_annual_heatmap(df, output):

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    pivot = df.pivot(
        index="dezena",
        columns="ano",
        values="z_score",
    )

    fig, ax = plt.subplots(figsize=(16, 10))

    sns.heatmap(
        pivot,
        cmap="RdBu_r",
        center=0,
        vmin=-3,
        vmax=3,
        linewidths=0.3,
        ax=ax,
    )

    ax.set_title(
        "Desvios de frequência por dezena e ano"
    )

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_autocorrelation(df, output):

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    pivot = df.pivot(
        index="dezena",
        columns="lag",
        values="autocorrelation",
    )

    fig, ax = plt.subplots(figsize=(14, 10))

    sns.heatmap(
        pivot,
        cmap="RdBu_r",
        center=0,
        ax=ax,
    )

    ax.set_title(
        "Autocorrelação temporal por dezena"
    )

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_permutation_persistence(
    report,
    simulated,
    output,
):

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 9),
    )

    axes = axes.ravel()

    for i, (_, row) in enumerate(
        report.iterrows()
    ):

        ax = axes[i]

        ax.hist(
            simulated[:, i],
            bins=40,
            density=True,
            alpha=0.7,
            label="Permutações",
        )

        ax.axvline(
            row["observed_correlation"],
            color="red",
            linestyle="--",
            linewidth=2,
            label="Observado",
        )

        ax.axvline(
            row["simulated_mean"],
            color="black",
            linestyle=":",
            linewidth=2,
            label="Média simulada",
        )

        ax.set_title(
            f'Janela: {int(row["window"])}\n'
            f'p ajustado: {row["p_adjusted"]:.5f}'
        )

        ax.set_xlabel("Correlação")
        ax.set_ylabel("Densidade")
        ax.legend()

    for ax in axes[len(report):]:
        ax.set_visible(False)

    fig.suptitle(
        "Teste de permutação — Persistência temporal"
    )

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_current_delays(
    statistics,
    output,
):

    output = Path(output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = statistics.sort_values("dezena")

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    ax.bar(
        data["dezena"],
        data["atraso_atual"],
        alpha=0.8,
        label="Atraso atual",
    )

    ax.axhline(
        2 / 3,
        color="red",
        linestyle="--",
        label="Média teórica: 0,6667",
    )

    ax.set_xticks(range(1, 26))
    ax.set_xlabel("Dezena")
    ax.set_ylabel("Concursos de atraso")

    ax.set_title(
        "Atraso atual por dezena"
    )

    ax.legend()

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_delay_distribution(
    distribution,
    output,
):

    output = Path(output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        5, 5,
        figsize=(20, 16),
    )

    axes = axes.ravel()

    for number in range(1, 26):

        ax = axes[number - 1]

        data = distribution[
            distribution["dezena"] == number
        ]

        ax.bar(
            data["atraso"],
            data["probabilidade_empirica"],
            alpha=0.6,
            label="Empírica",
        )

        ax.plot(
            data["atraso"],
            data["probabilidade_uniforme"],
            "o--",
            markersize=3,
            label="Uniforme",
        )

        ax.plot(
            data["atraso"],
            data["probabilidade_individual"],
            "s:",
            markersize=3,
            label="Individual",
        )

        ax.set_title(
            f"Dezena {number:02d}"
        )

        ax.set_xlabel("Atraso")
        ax.set_ylim(0, 0.8)

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.96),
    )

    fig.suptitle(
        "Distribuição dos atrasos por dezena"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.93]
    )

    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_delay_inference(tables, reports, alpha):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(reports / f"delay_{name}.png", dpi=150)
        plt.close(fig)

    survival = tables["delay_survival"]
    pooled = survival.query("dezena == 0")
    for log in (False, True):
        fig, ax = plt.subplots(figsize=(9, 5))
        for _, group in survival.query("dezena != 0").groupby("dezena"):
            ax.plot(group.atraso, group.sobrevivencia, color="gray", alpha=.16)
        ax.plot(pooled.atraso, pooled.sobrevivencia, "o", label="Agregada")
        ax.plot(pooled.atraso, pooled.uniforme, label="Uniforme")
        ax.plot(pooled.atraso, pooled.individual, "--", label="Mistura individual")
        if log:
            ax.set_yscale("log", nonpositive="mask")
        ax.set(title="Sobrevivência dos atrasos • dezenas em cinza",
               xlabel="Ausências consecutivas (k)", ylabel="P(A ≥ k)")
        ax.legend()
        save(fig, "survival_log" if log else "survival")

    h = tables["delay_hazard_aggregated"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.vlines(h.atraso, h.wilson_pontual_inf, h.wilson_pontual_sup,
              label=f"Wilson pontual {(1-alpha):.0%}")
    ax.plot(h.atraso, h.probabilidade, "o", label="Observada")
    ax.plot(h.atraso, h.uniforme, "--", label="Uniforme")
    ax.plot(h.atraso, h.individual, ":", label="Individual ponderada")
    ax.set_xticks(h.atraso, [f"{k}+" if tail else str(k) for k, tail in zip(h.atraso,h.cauda)])
    ax.set(title="Aparição no próximo concurso", xlabel="Atraso atual", ylabel="Probabilidade")
    ax.legend()
    save(fig, "hazard")

    h = tables["delay_hazard"].copy()
    h["faixa"] = h.atraso.astype(str) + h.cauda.map({True:"+", False:""})
    grid = h.pivot(index="dezena", columns="faixa", values="probabilidade")
    grid = grid[sorted(grid, key=lambda x: (int(x.rstrip("+")), x.endswith("+")))]
    fig, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(grid*100, center=60, cmap="RdBu", annot=True, fmt=".1f", ax=ax,
                cbar_kws={"label":"Aparição (%)"})
    ax.set(title="Probabilidade condicional por dezena", xlabel="Atraso (+ indica cauda)")
    save(fig, "hazard_heatmap")

    models = tables["delay_model_comparison"].query("dezena != 0")
    fig, ax = plt.subplots(figsize=(11, 5))
    delta = models.pivot(index="dezena", columns="modelo", values="log_loss")
    gain = delta.uniforme - delta.individual
    ax.bar(gain.index, gain, color="teal")
    ax.set_xticks(gain.index)
    ax.set(title="Ajuste na amostra • valores positivos favorecem o modelo individual",
           xlabel="Dezena", ylabel="Log loss uniforme − individual")
    save(fig, "model_comparison")


def plot_associations(tables, reports):
    import numpy as np

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(reports / (name+".png"), dpi=150)
        plt.close(fig)

    if "repetition_distribution" in tables:
        d = tables["repetition_distribution"]
        fig, ax = plt.subplots(figsize=(9,5))
        ax.bar(d.repeticoes, d.frequencia*100, label="Histórico")
        ax.plot(d.repeticoes,d.teorica*100,"o-",color="orange",label="Hipergeométrica")
        ax.set(xlabel="Dezenas repetidas", ylabel="Frequência (%)", xticks=d.repeticoes)
        ax.legend()
        save(fig,"repetition_distribution")
        for name, col, title in [("window","janela","Últimos concursos"),
                                 ("lag","lag","Distância entre concursos")]:
            key = "repetition_by_"+name
            t = tables[key]
            fig, ax = plt.subplots(figsize=(10,4))
            ax.plot(t[col].astype(str), t.media, "o-")
            ax.axhline(9,ls="--",color="gray",label="Média uniforme")
            ax.set(xlabel=title,ylabel="Média de repetições")
            ax.legend()
            save(fig,key)
        t = tables["repetition_transition_matrix"].set_index("origem").filter(regex="^p_")*100
        t.columns = t.index
        fig, ax = plt.subplots(figsize=(10,7))
        sns.heatmap(t,annot=True,fmt=".1f",cmap="Blues",ax=ax)
        ax.set(title="Transição entre repetições (%)",xlabel="Seguinte",ylabel="Atual")
        save(fig,"repetition_transition_heatmap")

    if "pair_correlations" in tables:
        pairs = tables["pair_correlations"]
        for col, center, name, title in [
            ("frequencia",.35,"pair_cooccurrence","Frequência conjunta"),
            ("lift_corrigido",1,"pair_adjusted_lift","Lift corrigido"),
            ("phi",-1/24,"pair_correlation","Phi contemporâneo")]:
            grid = np.full((25,25),np.nan)
            i,j = pairs.a-1,pairs.b-1
            grid[i,j] = grid[j,i] = pairs[col]
            fig, ax = plt.subplots(figsize=(9,8))
            sns.heatmap(grid,center=center,cmap="RdBu_r",square=True,ax=ax,
                        xticklabels=range(1,26),yticklabels=range(1,26))
            ax.set_title(f"{title} • referência {center:.4f}")
            save(fig,name+"_heatmap")
        fig, ax = plt.subplots(figsize=(9,5))
        ax.hist(tables["trio_correlations"].residuo,bins=35)
        ax.axvline(0,color="gray",ls="--")
        ax.set(xlabel="Resíduo padronizado sob sorteio uniforme",ylabel="Trios")
        save(fig,"trio_deviation_distribution")
        t = tables["temporal_cross_correlations"]
        lags = t.lag.unique()
        rows = (len(lags)+1)//2
        fig, axes = plt.subplots(rows,2,figsize=(14,6*rows),squeeze=False)
        limit = t.phi.abs().max()
        for lag,ax in zip(lags,axes.flat):
            grid = t[t.lag==lag].pivot(index="a",columns="b",values="phi")
            sns.heatmap(grid,cmap="RdBu_r",vmin=-limit,vmax=limit,ax=ax,square=True)
            ax.set(title=f"Phi temporal • lag {lag}",xlabel="B futura",ylabel="A anterior")
        for ax in list(axes.flat)[len(lags):]:
            ax.remove()
        save(fig,"temporal_cross_correlation_heatmap")


def plot_structures(tables, reports):
    """Contrasta frequências por concurso com o universo uniforme."""
    import numpy as np

    history = tables["structural_features_history"]
    blue, orange = "#126782", "#c44900"

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(reports / (name+".png"),dpi=150)
        plt.close(fig)

    def panels(key, labels, filename=None):
        t = tables[key]
        if "janela" in t:
            t = t[t.janela==len(history)]
        cols = min(len(labels),2)
        fig,axes = plt.subplots((len(labels)+1)//2,cols,squeeze=False,
                                figsize=(11,3.6*((len(labels)+1)//2)))
        for ax,(name,title) in zip(axes.flat,labels):
            d = t[t.padrao==name]
            x = d.categoria.to_numpy(dtype=float)
            ax.bar(x,100*d.empirica,color=blue,alpha=.8,label="Histórico")
            ax.plot(x,100*d.teorica,color=orange,marker="." if len(x)<30 else None,
                    lw=1.7,label="Universo uniforme")
            ax.set(title=title,ylabel="Frequência (%)")
            if len(x)<=15:
                ax.set_xticks(x)
            ax.legend(fontsize=8)
        save(fig,filename or key)

    panels("parity_distribution",[("pares","Dezenas pares por concurso • ímpares = 15 − pares")])
    panels("sum_distribution",[("soma","Soma das dezenas")])
    panels("border_center_distribution",[("moldura","Moldura"),("miolo","Miolo")])
    panels("diagonal_distribution",[("diagonal_principal","Diagonal principal"),
                                    ("diagonal_secundaria","Diagonal secundária")])
    panels("adjacency_distribution",[("adj_horizontal","Pares horizontais"),
        ("adj_vertical","Pares verticais"),("adj_diagonal","Pares diagonais"),
        ("componentes","Componentes ortogonais")])
    panels("consecutive_sequences",[("sequencias","Número de sequências"),
        ("maior_sequencia","Maior comprimento"),("isoladas","Dezenas isoladas"),
        ("consecutivos","Pares numéricos consecutivos")])
    panels("number_gaps_distribution",[("intervalo","Distância entre dezenas sucessivas"),
                                       ("maior_intervalo","Maior distância por concurso")])
    d = tables["sum_distribution"]
    fig,ax = plt.subplots(figsize=(10,4))
    ax.step(d.categoria,d.acumulada,where="post",label="Histórico",color=blue)
    ax.step(d.categoria,d.acumulada_teorica,where="post",label="Universo uniforme",color=orange,ls="--")
    ax.set(xlabel="Soma",ylabel="Probabilidade acumulada")
    ax.legend()
    save(fig,"sum_cumulative_distribution")
    fig,ax = plt.subplots(figsize=(12,5))
    ax.scatter(history.concurso,history.soma,s=3,color="gray",alpha=.2,label="Soma")
    for col in history.filter(regex="^media_movel_soma_"):
        ax.plot(history.concurso,history[col],lw=1,label=col.split("_")[-1])
    ax.axhline(195,color="black",ls="--",label="Esperança")
    ax.set(xlabel="Concurso",ylabel="Soma",title="Médias móveis até o concurso indicado")
    ax.legend(ncol=4,fontsize=8)
    save(fig,"sum_rolling_mean")
    for axis,name in [("linha","row"),("coluna","column")]:
        t = tables[name+"_distribution"]
        d = t[t.padrao.str.match(axis+"_[1-5]$")].copy()
        d["dif"] = 100*(d.empirica-d.teorica)
        grid = d.pivot(index="padrao",columns="categoria",values="dif")
        grid.index = range(1,6)
        grid.columns = range(6)
        fig,ax = plt.subplots(figsize=(9,4))
        sns.heatmap(grid,cmap="RdBu_r",center=0,annot=True,fmt="+.2f",ax=ax)
        ax.set(ylabel=axis.capitalize(),xlabel="Dezenas ocupadas",
               title="Frequência observada menos teórica em pontos percentuais")
        save(fig,name+"_occupancy")
    t = tables["structural_statistical_tests"].dropna(subset=["p_holm"]).nsmallest(16,"p_value")
    fig,ax = plt.subplots(figsize=(9,6))
    ax.barh(t.padrao.str.replace("_"," "),t.cohen_w,color=np.where(t.significativo,orange,blue))
    ax.invert_yaxis()
    ax.set(title="16 menores p-valores • destaques em laranja após Holm",
           xlabel="Tamanho do efeito (w de Cohen)")
    save(fig,"structural_pattern_comparison")


def plot_engine(tables,reports):
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(reports/(name+".png"),dpi=150)
        plt.close(fig)

    def bars(values,labels,title,xlabel,name):
        fig,ax = plt.subplots(figsize=(10,max(3,len(values)*.55+1.7)))
        container = ax.barh(labels,values,color="#156879")
        ax.bar_label(container,padding=4,fmt="%.5g")
        ax.set(title=title,xlabel=xlabel)
        ax.margins(x=.2)
        save(fig,name)

    if "filter_pipeline_report" in tables:
        r = tables["filter_pipeline_report"]
        initial = tables["combination_universe_summary"].universo.iloc[0]
        final = r.aprovadas.iloc[-1] if len(r) else initial
        fig,ax = plt.subplots(figsize=(max(9,2*len(r)),5))
        ax.bar([0,len(r)+1],[initial,final],color="#156879")
        for i,row in enumerate(r.itertuples(),1):
            ax.bar(i,row.removidas,bottom=row.aprovadas,color="#c45219",edgecolor="#c45219")
            ax.text(i,row.recebidas,f"−{row.removidas}",ha="center",va="bottom")
        ax.set_xticks(range(len(r)+2),["Universo",*r.filtro,"Restantes"],rotation=25,ha="right")
        ax.set(ylim=(0,initial*1.12),ylabel="Combinações",title=f"Filtragem sequencial • {final} candidatas")
        save(fig,"filter_pipeline_waterfall")
        d = tables["filter_individual_impact"]
        if len(d):
            bars(d.percentual_removido,d.filtro,"Impacto isolado sobre o universo",
                 "Remoção (%)","filter_individual_impact")
    if "filter_coverage_summary" in tables:
        d = tables["filter_coverage_summary"]
        bars(d.diferenca_pp,d.filtro,"Cobertura histórica menos fração preservada",
             "Diferença (pontos percentuais)","filter_coverage_comparison")
    if "combination_benchmarks" in tables:
        d = tables["combination_benchmarks"]
        bars(d.segundos,d.operacao,"Desempenho no universo completo","Segundos","combination_benchmarks")


def plot_scoring(tables,histograms,primary,reports):
    import numpy as np

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(reports/(name+".png"),dpi=150)
        plt.close(fig)

    fig,ax = plt.subplots(figsize=(10,4))
    ax.stairs(histograms[primary],np.linspace(0,1,81),fill=True,color="#156879")
    ax.set(title=primary,xlabel="Índice experimental",ylabel="Candidatas")
    save(fig,"score_distribution")
    t = tables["scoring_strategy_summary"].sort_values("media")
    fig,ax = plt.subplots(figsize=(10,6))
    ax.errorbar(t.media,t.estrategia,xerr=t.dp,fmt="o",color="#126782",capsize=4)
    ax.set(title="Dispersão dos índices por estratégia",xlabel="Média e um desvio padrão")
    save(fig,"scoring_strategy_comparison")
    t = tables["scoring_benchmarks"]
    fig,axes = plt.subplots(1,2,figsize=(13,6))
    for ax,stage in zip(axes,["grupo completo","estratégia"]):
        d = t[t.etapa==stage]
        ax.barh(d.nome,d.segundos,color="#156879")
        ax.set(xlabel="Segundos",title="Extração por grupo" if stage=="grupo completo" else "Pontuação e seleção")
    save(fig,"scoring_benchmarks")
    if "scoring_feature_contributions" in tables:
        d = tables["scoring_feature_contributions"]
        d = d[d.estrategia==primary].pivot(index="posicao",columns="grupo",values="contribuicao").head(10)
        fig,ax = plt.subplots(figsize=(11,5))
        d.plot.barh(stacked=True,ax=ax,colormap="viridis")
        ax.invert_yaxis()
        ax.legend(loc="upper left",bbox_to_anchor=(1,1))
        ax.set(title=primary,xlabel="Contribuição ponderada",ylabel="Posição original")
        save(fig,"feature_contributions")
        grid = tables["scoring_strategy_comparison"].pivot(index="a",columns="b",values="comuns")
        fig,ax = plt.subplots(figsize=(11,9))
        sns.heatmap(grid,cmap="Blues",annot=True,fmt="d",ax=ax,square=True)
        ax.set(title="Combinações em comum nos rankings",xlabel="",ylabel="")
        save(fig,"strategy_ranking_overlap")
