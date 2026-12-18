"""Relatório com seções substituíveis para execução independente dos blocos."""
from datetime import datetime


def repetition_section(t, cfg):
    s = t["repetition_statistics"].iloc[0]
    tests = t["repetition_statistical_tests"]
    a,b = tests[tests.lag==1].itertuples()
    c = t["repetition_conditional_probabilities"].iloc[-1]
    return f"""## Repetições

Cada janela de w concursos contém w−1 comparações consecutivas. Moda mínima em empates e
variância populacional. O modelo A (uniforme independente) implica uma hipergeométrica
de suporte 5 a 15, média 9 e variância 1,5. Sob A, para cada lag, as interseções
formam cadeias com a mesma lei condicional para qualquer concurso anterior.

No modelo C (histórico), a média foi {s.media:.5f}, variância {s.variancia:.5f},
mediana {s.mediana:g} e moda {s.moda:g}. A probabilidade de aparecer após presença foi
{c.p_presente:.3%} e após ausência {c.p_ausente:.3%} (dezena 0 agrega exposições).

No lag 1, Pearson com classes esperadas agrupadas até pelo menos cinco observações
deu χ² = {a.chi2:.4f} ({a.gl:g} gl), p = {a.p_value:.6g}, Holm = {a.p_holm:.6g},
w de Cohen = {a.cohen_w:.4f} e distância de variação total sem agrupamento = {a.tv:.4f}.
Sob B, {cfg['repetition_permutations']} permutações de linhas preservaram todas as dezenas
e coocorrências. A diferença da média frente a {b.referencia:.5f} foi {b.efeito:+.5f}
(p bilateral = {b.p_value:.6g}, Holm = {b.p_holm:.6g}).

Lags significativos por Holm em famílias separadas de {len(tests)//2} testes
- Aderência a A — {tests.loc[(tests.teste==a.teste)&(tests.p_holm<=cfg['significance_level']), 'lag'].tolist() or 'nenhum'}
- Médias sob B — {tests.loc[(tests.teste==b.teste)&(tests.p_holm<=cfg['significance_level']), 'lag'].tolist() or 'nenhum'}
"""


def correlation_section(t, cfg):
    alpha = cfg["significance_level"]
    lines = ["""## Associações

O modelo C é o histórico observado. No modelo A, cada concurso uniforme independente
tem 15 dezenas entre 25. A coocorrência esperada é 0,35 para pares e 0,35 × 13/23
para trios. Phi esperado é −1/24 para pares, P(A|B) = 14/24 e lift = 35/36.
Dividimos o lift convencional pelo lift teórico de cada ordem. Os resíduos usam
o desvio padrão binomial. Testes binomiais exatos bilaterais comparam frequências
conjuntas com A e também respondem a desvios marginais.

### Famílias contemporâneas
"""]
    for key, title, cols in [("pair_correlations","Pares",["a","b"]),
                              ("trio_correlations","Trios",["a","b","c"])]:
        table = t[key]
        def label(r):
            return "–".join(str(int(r[c])) for c in cols)
        sig = table[table.p_holm<=alpha]
        lines.append(f"- {title} ({len(table)}) com {len(sig)} por Holm e {(table.p_bh<=alpha).sum()} por BH.")
        for _, r in sig.iterrows():
            lines.append(f"  - {label(r)} com {int(r.contagem)} ocorrências, desvio {r.desvio_relativo:+.2%}, "
                         f"lift corrigido {r.lift_corrigido:.4f}, Holm {r.p_holm:.6g}.")
        for side, r in [("mínimo",table.loc[table.desvio.idxmin()]),("máximo",table.loc[table.desvio.idxmax()])]:
            lines.append(f"  - Extremo {side} em {label(r)} com {int(r.contagem)} ocorrências "
                         f"frente a {r.esperado:.2f} e resíduo {r.residuo:+.3f}.")
    lines.append(f"""
### Testes globais contemporâneos

Comparamos média dos quadrados e máximo absoluto dos resíduos de A em cada ordem.
Usamos {cfg['uniform_simulations']} históricos uniformes e {cfg['margin_simulations']} matrizes
sob B, referência condicional com marginais individuais distintas e tamanho fixo.
Cada rodada pareia concursos aleatoriamente e troca presenças exclusivas em blocos 2×2.
Verificamos as duas margens a cada amostra após {cfg['burn_in']} rodadas iniciais e
{cfg['thinning']} entre amostras. A autocorrelação de lag 1 dos resumos avalia a mistura
parcialmente. Uma cadeia curta não garante convergência, portanto B é exploratório.
Cada modelo tem sua própria família de quatro testes de cauda superior.

| Modelo | Grupo | Medida | Observado | Média simulada | Autocorr. | p | Holm |
|---|---|---|---:|---:|---:|---:|---:|""")
    for r in t["correlation_statistical_tests"].itertuples():
        lines.append(f"| {r.modelo} | {r.familia} | {r.teste} | {r.observado:.4f} | "
                     f"{r.media_simulada:.4f} | {r.autocorr_sim_lag1:.3f} | {r.p_value:.5f} | {r.p_holm:.5f} |")
    temp = t["temporal_cross_correlations"]
    sig = temp[temp.p_holm<=alpha]
    strongest = temp.loc[temp.phi.abs().idxmax()]
    lines.append(f"""
### Dependência temporal

Em {len(temp)} direções e lags combinados, comparamos |Phi| com {cfg['temporal_permutations']}
permutações de concursos completos. A linha A antecede a coluna B. As margens usam
os recortes alinhados e a diagonal de autocorrelação foi excluída. As matrizes estão
em formato longo por lag, A e B. Encontramos {len(sig)} associações por Holm
e {(temp.p_bh<=alpha).sum()} por BH. O maior |Phi| ocorreu em {int(strongest.a)} → {int(strongest.b)}
no lag {int(strongest.lag)}, com Phi {strongest.phi:+.4f}, diferença de {100*strongest.diferenca:+.3f}
pontos percentuais e Holm {strongest.p_holm:.5f}.""")
    for r in sig.itertuples():
        lines.append(f"- {r.a} → {r.b}, lag {r.lag}, Phi {r.phi:.5f}, Holm {r.p_holm:.6g}.")
    global_table = t["correlation_statistical_tests"]
    rejected = global_table.p_holm <= alpha
    lines.append("\n### Síntese dos modelos")
    for model in ("A", "B"):
        n = (rejected & (global_table.modelo == model)).sum()
        lines.append(f"\nSob {model}, {n} de quatro testes globais rejeitaram a referência após Holm.")
    if rejected[global_table.modelo=="A"].any() and not rejected[global_table.modelo=="B"].any():
        lines.append("Os desvios globais frente à uniformidade são compatíveis com heterogeneidade "
                     "das frequências individuais. A comparação exploratória com margens fixas "
                     "não estabelece uma interação específica entre dezenas.")
    if sig.empty:
        lines.append("\nNão houve evidência temporal significativa entre dezenas distintas nos lags testados após Holm.")
    return "\n".join(lines)


def write_association_report(t, cfg, contests, path):
    marker = "\n<!-- bloco -->\n"
    header = f"# Repetições e correlações • {len(contests)} concursos até {contests.iloc[-1]}\n"
    parts = path.read_text(encoding="utf8").split(marker) if path.exists() else []
    if len(parts)!=4 or parts[0]!=header:
        parts = [header,"","",""]
    note = (f"\n\nSemente {cfg['random_seed']}, α = {cfg['significance_level']}. "
            f"Execução de {datetime.now():%d/%m/%Y %Hh%M}.\n")
    if "repetition_history" in t:
        parts[1] = repetition_section(t,cfg)+note
    if "pair_correlations" in t:
        parts[2] = correlation_section(t,cfg)+note
    parts[3] = """## Interpretação e limitações

Holm é a referência confirmatória por família. Benjamini–Hochberg (BH) é exploratório,
pois a dependência entre testes pode invalidar seu controle de falsos descobrimentos.
As simulações usam (excedências + 1)/(réplicas + 1) e têm precisão finita.
As permutações pressupõem ordem intercambiável. Associações frente ao modelo uniforme
não isolam interação além das marginais. A ausência de rejeição não prova independência.

Contagem e frequência histórica de repetições, médias de lifts corrigidos e diferenças
temporais podem ser investigadas como features. O ajuste deve usar só concursos anteriores
ao alvo. Nenhum ganho preditivo ou direção de peso foi estabelecido.
"""
    path.write_text(marker.join(parts), encoding="utf8")
