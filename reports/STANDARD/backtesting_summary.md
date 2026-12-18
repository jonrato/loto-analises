# Avaliação retrospectiva • STANDARD

Os resultados anteriores já usaram o histórico completo para exploração. O teste é retrospectivo e não constitui validação independente. Uma avaliação prospectiva exigirá congelar a regra antes dos resultados futuros, posteriores ao concurso 3857.

| Período | Concursos | Datas |
|---|---|---|
| train | 1–2314 | 2003-09-29 a 2021-08-21 |
| validation | 2315–3085 | 2021-08-23 a 2024-04-22 |
| test | 3086–3857 | 2024-04-23 a 2026-12-17 |
| validation_used | 2886–3085 | 2023-08-10 a 2024-04-22 |
| test_used | 3658–3857 | 2026-04-10 a 2026-12-17 |

Janela expanding com reajuste a cada 1 concurso(s), K = 100 jogos distintos e 100000 candidatas por origem. Semente 42 e referências aleatórias com sementes [11, 23, 37, 53, 71]. Cada alvo é avaliado após a seleção. Concursos filtrados permanecem no denominador. FAST e STANDARD usam subuniversos comuns sem reposição e sem inserir o resultado real. O percentil é aproximado nesses modos, com posto exato e MRR indisponíveis. Hit Rate e Recall medem a presença do resultado nos K jogos realmente selecionados.

Sob sorteios uniformes cada jogo tem média 9 e variância 1,5 pela hipergeométrica. Para o melhor jogo simulamos 200 resultados uniformes comuns por origem e comparamos cada um com a carteira inteira, preservando sobreposição. As sementes são agregadas por concurso antes dos testes pareados. Bootstrap circular de blocos para IC de 95% e permutação bilateral de sinais por blocos de até 5 concursos (4999 réplicas). A permutação pressupõe simetria dos contrastes sob a hipótese nula. Holm por fase sobre estratégias e referências controla as comparações. BH é exploratório. A otimização adaptativa torna os resultados de validação exploratórios mesmo após correção.

## Diferenças frente à seleção uniforme

| Fase | Estratégia | Acertos | Referência | Diferença | IC 95% | p Holm |
|---|---|---:|---:|---:|---|---:|
| test | conservative | 8.9830 | 9.0024 | -0.0194 | [-0.1129, +0.0736] | 1.0000 |
| test | correlation_only | 8.9690 | 9.0024 | -0.0334 | [-0.1231, +0.0552] | 1.0000 |
| test | delay_only | 8.9692 | 9.0024 | -0.0332 | [-0.1381, +0.0684] | 1.0000 |
| test | distribution_only | 9.0600 | 9.0024 | +0.0576 | [-0.0033, +0.1194] | 1.0000 |
| test | equal_weights | 8.9680 | 9.0024 | -0.0343 | [-0.1279, +0.0586] | 1.0000 |
| test | filtered_random | 9.0027 | 9.0024 | +0.0004 | [+0.0000, +0.0007] | 1.0000 |
| test | historical_only | 9.0013 | 9.0024 | -0.0011 | [-0.1005, +0.0977] | 1.0000 |
| test | optimized | 9.0213 | 9.0024 | +0.0190 | [-0.0791, +0.1176] | 1.0000 |
| test | original_weights | 8.9672 | 9.0024 | -0.0352 | [-0.1256, +0.0532] | 1.0000 |
| test | recent_only | 9.0071 | 9.0024 | +0.0047 | [-0.1135, +0.1229] | 1.0000 |
| test | regularized_marginal | 9.0034 | 9.0024 | +0.0010 | [-0.0982, +0.0997] | 1.0000 |
| test | repetition_only | 9.0349 | 9.0024 | +0.0325 | [-0.0748, +0.1439] | 1.0000 |
| validation | conservative | 9.0632 | 8.9981 | +0.0651 | [-0.0465, +0.1777] | 1.0000 |
| validation | correlation_only | 8.9666 | 8.9981 | -0.0315 | [-0.1166, +0.0537] | 1.0000 |
| validation | delay_only | 8.9741 | 8.9981 | -0.0240 | [-0.1253, +0.0823] | 1.0000 |
| validation | distribution_only | 9.0159 | 8.9981 | +0.0178 | [-0.0457, +0.0829] | 1.0000 |
| validation | equal_weights | 9.0496 | 8.9981 | +0.0515 | [-0.0587, +0.1631] | 1.0000 |
| validation | filtered_random | 8.9982 | 8.9981 | +0.0001 | [-0.0003, +0.0005] | 1.0000 |
| validation | historical_only | 9.1123 | 8.9981 | +0.1142 | [-0.0047, +0.2288] | 1.0000 |
| validation | optimized | 9.0860 | 8.9981 | +0.0879 | [-0.0330, +0.2045] | 1.0000 |
| validation | original_weights | 9.0753 | 8.9981 | +0.0772 | [-0.0318, +0.1883] | 1.0000 |
| validation | recent_only | 9.0709 | 8.9981 | +0.0727 | [-0.0364, +0.1787] | 1.0000 |
| validation | regularized_marginal | 9.1108 | 8.9981 | +0.1127 | [-0.0063, +0.2270] | 1.0000 |
| validation | repetition_only | 9.0305 | 8.9981 | +0.0323 | [-0.0808, +0.1392] | 1.0000 |

Não há evidência convincente de vantagem sobre a seleção uniforme. A seleção uniforme continua como referência. As janelas avaliadas não representam todos os anos e os dois modos têm alvos sobrepostos.

## Carteiras de jogos

Os desfechos secundários são exploratórios, com Holm por desfecho e fase. Concentrar dezenas entre jogos pode reduzir a cobertura da carteira mesmo com média por jogo semelhante. Cada simulação avalia todos os K jogos contra o mesmo sorteio.

- optimized, melhor com 11.2250 contra 11.9850, IC da diferença [-0.8820, -0.6400], Holm 0.0024.
- original_weights, melhor com 11.1350 contra 11.9850, IC da diferença [-0.9631, -0.7359], Holm 0.0024.
- optimized, ge11 com 0.8000 contra 1.0000, IC da diferença [-0.2500, -0.1500], Holm 0.0024.
- original_weights, ge11 com 0.7750 contra 1.0000, IC da diferença [-0.2750, -0.1750], Holm 0.0024.
- optimized, ge12 com 0.3700 contra 0.8530, IC da diferença [-0.5440, -0.4199], Holm 0.0024.
- original_weights, ge12 com 0.3500 contra 0.8530, IC da diferença [-0.5670, -0.4410], Holm 0.0024.

## Ablação na validação

Últimos 30 concursos avaliados. Diferenças positivas ao remover um grupo indicam melhora observada sem ele. Não estabelecem causalidade. A reversão inverte a frequência recente. O filtro experimental limita paridade a quantis históricos.

- apenas_pares com +0.00800 acertos por jogo e Holm 1.0000.
- correlation_only com -0.03633 acertos por jogo e Holm 1.0000.
- delay_only com +0.12100 acertos por jogo e Holm 1.0000.
- distribution_only com +0.18667 acertos por jogo e Holm 1.0000.
- diversificado com +0.01133 acertos por jogo e Holm 1.0000.
- estrutural com +0.00433 acertos por jogo e Holm 1.0000.
- historical_only com +0.24867 acertos por jogo e Holm 1.0000.
- pares_trios com +0.01167 acertos por jogo e Holm 1.0000.
- persistencia com +0.00000 acertos por jogo e Holm 1.0000.
- recent_only com +0.04867 acertos por jogo e Holm 1.0000.
- repetition_only com +0.09867 acertos por jogo e Holm 1.0000.
- reversao com +0.18467 acertos por jogo e Holm 1.0000.
- sem_correlation com +0.02533 acertos por jogo e Holm 1.0000.
- sem_distribution com -0.01133 acertos por jogo e Holm 1.0000.
- sem_exclusao com -0.00133 acertos por jogo e Holm 1.0000.
- sem_historical_frequency com +0.00033 acertos por jogo e Holm 1.0000.
- sem_recent_frequency com +0.04333 acertos por jogo e Holm 1.0000.
- sem_regularizacao com +0.00000 acertos por jogo e Holm 1.0000.
- sem_relative_delay com +0.03233 acertos por jogo e Holm 1.0000.
- sem_repetition com -0.00567 acertos por jogo e Holm 1.0000.

## Estabilidade exploratória

Os contrastes de validação variaram entre +0.0168 e +0.1480. Os recortes curtos por ano, semente, janela, tamanho de amostra e K não confirmam estabilidade.

Tempo nesta execução antes dos gráficos de 37.18 s. Pico do processo de 1428.9 MiB. Resultados intermediários podem vir do cache.
