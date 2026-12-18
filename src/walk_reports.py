"""Relatórios retrospectivos. Mantém cópias separadas por modo."""
from pathlib import Path
from shutil import copyfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .combination_engine import peak_mib
from .features import GROUPS


def present(tables,bounds,opts,selected,elapsed,saved,report_root=None):
    root = report_root or Path("reports")
    folder = root/opts["mode"]
    folder.mkdir(parents=True,exist_ok=True)

    def save(fig,name):
        path = folder/(name+".png")
        fig.tight_layout()
        fig.savefig(path,dpi=145)
        plt.close(fig)
        copyfile(path,root/path.name)

    def bars(table,key,labels,title,name,center=0):
        d = table.sort_values(key)
        fig,ax = plt.subplots(figsize=(10,max(4,len(d)*.34)))
        ax.barh(d[labels],d[key]-center,left=center,color="#126782")
        ax.axvline(center,color="#b34514")
        ax.set_title(title)
        save(fig,name)

    title = opts["mode"]
    common = [f"# Avaliação retrospectiva • {title}","",
        "Os resultados anteriores já usaram o histórico completo para exploração. O teste é "
        "retrospectivo e não constitui validação independente. Uma avaliação prospectiva exigirá "
        f"congelar a regra antes dos resultados futuros, posteriores ao concurso {opts['prospective_after']}.","",
        "| Período | Concursos | Datas |","|---|---|---|"]
    for k,v in bounds.items():
        common.append(f"| {k} | {v['first']}–{v['last']} | {v['start']} a {v['end']} |")
    size = opts["modes"][title]["candidates"]
    common += ["",f"Janela {opts['window']} com reajuste a cada {opts['refit_every']} concurso(s), "
        f"K = {opts['k']} jogos distintos e {size or 'todas as'} candidatas por origem. "
        f"Semente {opts['random_seed']} e referências aleatórias com sementes {opts['baseline_seeds']}. "
        "Cada alvo é avaliado após a seleção. Concursos filtrados permanecem no denominador. "
        "FAST e STANDARD usam subuniversos comuns sem reposição e sem inserir o resultado real. "
        "O percentil é aproximado nesses modos, com posto exato e MRR indisponíveis. Hit Rate e "
        "Recall medem a presença do resultado nos K jogos realmente selecionados.",
        "", "Sob sorteios uniformes cada jogo tem média 9 e variância 1,5 pela hipergeométrica. "
        f"Para o melhor jogo simulamos {opts['simulations']} resultados uniformes comuns por origem "
        "e comparamos cada um com a carteira inteira, preservando sobreposição. As sementes são "
        "agregadas por concurso antes dos testes pareados. Bootstrap circular de blocos para IC de 95% "
        f"e permutação bilateral de sinais por blocos de até {opts['block_length']} concursos "
        f"({opts['bootstrap']} réplicas). A permutação pressupõe simetria dos contrastes sob a hipótese "
        "nula. Holm por fase sobre estratégias e referências controla as comparações. BH é exploratório. "
        "A otimização adaptativa torna os resultados de validação exploratórios mesmo após correção.",""]
    lines = common.copy()
    if "backtesting_results" in tables:
        data = tables["backtesting_results"]
        phase = "test" if "test" in data.fase.values else "validation"
        d = data[data.fase==phase]
        focus = ["random_baseline","filtered_random","original_weights","optimized","equal_weights"]
        m = d[d.estrategia.isin(focus)].pivot_table(index="concurso",columns="estrategia",values="media")
        stats = tables["backtesting_statistical_tests"]
        other = stats[(stats.metrica!="media")&(stats.fase==phase)&
                      stats.estrategia.isin(["original_weights","optimized"])]
        stats = stats[(stats.baseline=="random_baseline")&(stats.metrica=="media")]
        lines += ["## Diferenças frente à seleção uniforme","",
            "| Fase | Estratégia | Acertos | Referência | Diferença | IC 95% | p Holm |",
            "|---|---|---:|---:|---:|---|---:|"]
        for r in stats.itertuples():
            lines.append(f"| {r.fase} | {r.estrategia} | {r.media:.4f} | {r.referencia:.4f} | "
                         f"{r.diferenca:+.4f} | [{r.ic_inf:+.4f}, {r.ic_sup:+.4f}] | {r.p_holm:.4f} |")
        test = stats[stats.fase=="test"]
        convincing = test[(test.p_holm<=.05)&(test.ic_inf>0)]
        if len(test):
            conclusion = ("Sinal retrospectivo positivo em "+", ".join(convincing.estrategia)
                          if len(convincing) else "Não há evidência convincente de vantagem sobre a seleção uniforme")
            lines += ["",conclusion+". A seleção uniforme continua como referência. As janelas avaliadas "
                      "não representam todos os anos e os dois modos têm alvos sobrepostos.",""]
        lines += ["## Carteiras de jogos", "",
            "Os desfechos secundários são exploratórios, com Holm por desfecho e fase. "
            "Concentrar dezenas entre jogos pode reduzir a cobertura da carteira mesmo com "
            "média por jogo semelhante. Cada simulação avalia todos os K jogos contra o mesmo sorteio.",""]
        for r in other.itertuples():
            lines.append(f"- {r.estrategia}, {r.metrica} com {r.media:.4f} contra {r.referencia:.4f}, "
                         f"IC da diferença [{r.ic_inf:+.4f}, {r.ic_sup:+.4f}], Holm {r.p_holm:.4f}.")
        p = stats[stats.fase==phase].sort_values("diferenca")
        bars(p,"media","estrategia",f"Média de acertos por jogo • {phase}","backtesting_strategy_comparison",9)
        fig,ax = plt.subplots(figsize=(10,6))
        ax.hlines(p.estrategia,p.ic_inf,p.ic_sup,color="#126782")
        ax.scatter(p.diferenca,p.estrategia,color="#126782")
        ax.axvline(0,color="#b34514")
        ax.set(xlabel="Diferença média por jogo frente à seleção uniforme",title=f"IC de 95% • {phase}")
        save(fig,"backtesting_confidence_intervals")
        dist = tables["backtesting_hits_distribution"]
        dist = dist[(dist.fase==phase)&dist.estrategia.isin(focus)]
        curve = dist.pivot(index="acertos",columns="estrategia",values="frequencia")
        curve["hipergeométrica"] = dist.groupby("acertos").teorica.first()
        ax = curve.plot(marker=".",figsize=(10,5),ylabel="Frequência",title=phase)
        save(ax.figure,"backtesting_hits_distribution")
        diff = m.sub(m.random_baseline,axis=0).drop(columns="random_baseline")
        for label,y in [("cumulative",diff.cumsum()),("rolling",diff.rolling(10,min_periods=1).mean())]:
            ax = y.plot(figsize=(10,5),title=f"Diferença frente à seleção uniforme • {phase}",
                        ylabel="Soma das médias por concurso" if label=="cumulative" else "Média móvel de até 10 concursos")
            ax.axhline(0,color="gray",ls="--")
            save(ax.figure,"backtesting_"+label+"_performance")
        annual = tables["backtesting_annual_results"]
        a = annual[annual.estrategia.isin(focus)].pivot(index=["fase","ano"],columns="estrategia",values="media")
        ax = (a-9).plot.bar(figsize=(10,5),rot=15,ylabel="Acertos acima de 9 por jogo")
        save(ax.figure,"backtesting_annual_comparison")
        s = tables["backtesting_strategy_summary"]
        s = s[s.estrategia.isin(focus)]
        ax = (s.pivot(index="estrategia",columns="fase",values="media")-9).plot.barh(
            figsize=(10,5),xlabel="Diferença frente à média teórica de 9")
        save(ax.figure,"validation_test_comparison")
    if "backtesting_ablation_results" in tables:
        a = tables["backtesting_ablation_results"]
        bars(a,"diferenca","estrategia","Variação na validação frente aos pesos originais","ablation_analysis")
        lines += ["","## Ablação na validação","",
            f"Últimos {int(a.n.max())} concursos avaliados. Diferenças positivas ao remover um grupo "
            "indicam melhora observada sem ele. Não estabelecem causalidade. A reversão inverte a "
            "frequência recente. O filtro experimental limita paridade a quantis históricos.",""]
        for r in a.itertuples():
            if r.estrategia!="original_weights":
                lines.append(f"- {r.estrategia} com {r.diferenca:+.5f} acertos por jogo e Holm {r.p_holm:.4f}.")
    if "strategy_robustness" in tables:
        r = tables["strategy_robustness"]
        lines += ["","## Estabilidade exploratória","",
                  f"Os contrastes de validação variaram entre {r.diferenca.min():+.4f} e {r.diferenca.max():+.4f}. "
                  "Os recortes curtos por ano, semente, janela, tamanho de amostra e K não confirmam estabilidade."]
    if selected:
        opt = [f"# Otimização {title}","",f"Estudo `{selected['study']}`, trial {selected['trial']}. "
               f"Objetivo pré-definido `{selected['objective']}`. O excesso médio usa como referência a "
               "média de acertos dos jogos aleatórios sem filtro, por concurso. O TPE otimiza só na "
               "validação. Pesos não negativos são normalizados após habilitação explícita dos grupos. "
               "O primeiro trial usa os pesos originais. A poda compara prefixos cronológicos iguais.",
               "","## Configuração congelada",""]
        opt += [f"- {g} com peso {v:.7f}" for g,v in selected["weights"].items()]
        opt += ["",f"Média na validação de {selected['validation']['mean']:.5f} acertos por jogo. "
                "A escolha entre trials pode superestimar o desempenho. As métricas secundárias "
                "não participam da escolha. A referência uniforme permanece disponível."]
        if "backtesting_results" in tables and len(test):
            row = test[test.estrategia=="optimized"].iloc[0]
            opt += ["",f"No teste a média foi {row.media:.5f}, variação de "
                    f"{row.media-selected['validation']['mean']:+.5f} em relação à validação. "
                    f"Contraste de {row.diferenca:+.5f} com IC [{row.ic_inf:+.5f}, {row.ic_sup:+.5f}] "
                    f"e Holm {row.p_holm:.5f}. {conclusion}. O teste permanece retrospectivo."]
        if "optimization_trials" in tables:
            trials = tables["optimization_trials"]
            complete = trials[trials.status=="COMPLETE"]
            opt += ["",f"Foram concluídos {len(complete)} de {len(trials)} trials. A importância "
                    "é o módulo da correlação de Spearman entre peso e objetivo nos trials completos. "
                    "A dependência entre pesos e a poda limitam essa leitura."]
            fig,ax = plt.subplots(figsize=(10,4))
            ax.scatter(complete.trial,complete.value,label="Completo")
            ax.step(complete.trial,complete.value.cummax(),where="post",color="#cc5511",label="Melhor até então")
            ax.set(xlabel="Trial",ylabel=selected["objective"])
            ax.legend()
            save(fig,"optimization_history")
            bars(tables["optimization_parameter_importance"],"importancia","grupo",
                 "Associação com o objetivo • |Spearman|","optimization_parameter_importance")
            fig,ax = plt.subplots(figsize=(10,5))
            ax.boxplot(complete[list(GROUPS)].to_numpy(),orientation="horizontal",tick_labels=list(GROUPS))
            save(ax.figure,"optimization_weight_distribution")
            sens = tables["optimization_weight_sensitivity"]
            ax = sens.iloc[1:].pivot(index="grupo",columns="perturbacao",values="diferenca").plot.barh(
                figsize=(10,5),xlabel="Δ de acertos após perturbar e renormalizar")
            save(ax.figure,"optimization_weight_sensitivity")
        (folder/"optimization_summary.md").write_text("\n".join(opt)+"\n")
        copyfile(folder/"optimization_summary.md",root/"optimization_summary.md")
    lines += ["",f"Tempo nesta execução antes dos gráficos de {elapsed:.2f} s. Pico do processo "
              f"de {peak_mib():.1f} MiB. Resultados intermediários podem vir do cache."]
    (folder/"backtesting_summary.md").write_text("\n".join(lines)+"\n")
    copyfile(folder/"backtesting_summary.md",root/"backtesting_summary.md")
