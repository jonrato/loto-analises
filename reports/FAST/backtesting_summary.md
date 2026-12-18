# Avaliação retrospectiva • FAST

Os resultados anteriores já usaram o histórico completo para exploração. O teste é retrospectivo e não constitui validação independente. Uma avaliação prospectiva exigirá congelar a regra antes dos resultados futuros, posteriores ao concurso 3857.

| Período | Concursos | Datas |
|---|---|---|
| train | 1–2314 | 2003-09-29 a 2021-08-21 |
| validation | 2315–3085 | 2021-08-23 a 2024-04-22 |
| test | 3086–3857 | 2024-04-23 a 2026-12-17 |
| validation_used | 3056–3085 | 2024-03-18 a 2024-04-22 |
| test_used | 3828–3857 | 2026-11-12 a 2026-12-17 |

Janela expanding com reajuste a cada 1 concurso(s), K = 100 jogos distintos e 10000 candidatas por origem. Semente 42 e referências aleatórias com sementes [11, 23, 37, 53, 71]. Cada alvo é avaliado após a seleção. Concursos filtrados permanecem no denominador. FAST e STANDARD usam subuniversos comuns sem reposição e sem inserir o resultado real. O percentil é aproximado nesses modos, com posto exato e MRR indisponíveis. Hit Rate e Recall medem a presença do resultado nos K jogos realmente selecionados.

Sob sorteios uniformes cada jogo tem média 9 e variância 1,5 pela hipergeométrica. Para o melhor jogo simulamos 200 resultados uniformes comuns por origem e comparamos cada um com a carteira inteira, preservando sobreposição. As sementes são agregadas por concurso antes dos testes pareados. Bootstrap circular de blocos para IC de 95% e permutação bilateral de sinais por blocos de até 5 concursos (4999 réplicas). A permutação pressupõe simetria dos contrastes sob a hipótese nula. Holm por fase sobre estratégias e referências controla as comparações. BH é exploratório. A otimização adaptativa torna os resultados de validação exploratórios mesmo após correção.

## Diferenças frente à seleção uniforme

| Fase | Estratégia | Acertos | Referência | Diferença | IC 95% | p Holm |
|---|---|---:|---:|---:|---|---:|
| test | conservative | 8.8887 | 8.9998 | -0.1111 | [-0.2429, +0.0273] | 1.0000 |
| test | correlation_only | 8.9000 | 8.9998 | -0.0998 | [-0.2491, +0.0420] | 1.0000 |
| test | delay_only | 9.0707 | 8.9998 | +0.0709 | [-0.0993, +0.2555] | 1.0000 |
| test | distribution_only | 9.0237 | 8.9998 | +0.0239 | [-0.0806, +0.1246] | 1.0000 |
| test | equal_weights | 8.9157 | 8.9998 | -0.0841 | [-0.2007, +0.0455] | 1.0000 |
| test | filtered_random | 9.0001 | 8.9998 | +0.0003 | [-0.0005, +0.0012] | 1.0000 |
| test | historical_only | 8.9000 | 8.9998 | -0.0998 | [-0.2482, +0.0338] | 1.0000 |
| test | optimized | 8.9530 | 8.9998 | -0.0468 | [-0.1877, +0.0965] | 1.0000 |
| test | original_weights | 8.9157 | 8.9998 | -0.0841 | [-0.1931, +0.0436] | 1.0000 |
| test | recent_only | 8.9467 | 8.9998 | -0.0531 | [-0.2031, +0.1123] | 1.0000 |
| test | regularized_marginal | 8.9000 | 8.9998 | -0.0998 | [-0.2495, +0.0339] | 1.0000 |
| test | repetition_only | 9.0657 | 8.9998 | +0.0659 | [-0.0773, +0.2445] | 1.0000 |
| validation | conservative | 9.0320 | 8.9941 | +0.0379 | [-0.1862, +0.2543] | 1.0000 |
| validation | correlation_only | 8.9257 | 8.9941 | -0.0684 | [-0.2097, +0.0706] | 1.0000 |
| validation | delay_only | 8.9967 | 8.9941 | +0.0026 | [-0.1547, +0.1485] | 1.0000 |
| validation | distribution_only | 9.0733 | 8.9941 | +0.0793 | [-0.0739, +0.2429] | 1.0000 |
| validation | equal_weights | 8.9480 | 8.9941 | -0.0461 | [-0.2453, +0.1617] | 1.0000 |
| validation | filtered_random | 8.9940 | 8.9941 | -0.0001 | [-0.0008, +0.0008] | 1.0000 |
| validation | historical_only | 9.1187 | 8.9941 | +0.1246 | [-0.1025, +0.3487] | 1.0000 |
| validation | optimized | 9.1383 | 8.9941 | +0.1443 | [-0.0754, +0.3545] | 1.0000 |
| validation | original_weights | 8.9737 | 8.9941 | -0.0204 | [-0.2087, +0.1747] | 1.0000 |
| validation | recent_only | 8.9710 | 8.9941 | -0.0231 | [-0.2382, +0.1943] | 1.0000 |
| validation | regularized_marginal | 9.1157 | 8.9941 | +0.1216 | [-0.1053, +0.3458] | 1.0000 |
| validation | repetition_only | 9.0310 | 8.9941 | +0.0369 | [-0.1163, +0.2002] | 1.0000 |

Não há evidência convincente de vantagem sobre a seleção uniforme. A seleção uniforme continua como referência. As janelas avaliadas não representam todos os anos e os dois modos têm alvos sobrepostos.

## Carteiras de jogos

Os desfechos secundários são exploratórios, com Holm por desfecho e fase. Concentrar dezenas entre jogos pode reduzir a cobertura da carteira mesmo com média por jogo semelhante. Cada simulação avalia todos os K jogos contra o mesmo sorteio.

- optimized, melhor com 11.5000 contra 12.0133, IC da diferença [-0.7400, -0.2867], Holm 0.3672.
- original_weights, melhor com 11.4333 contra 12.0133, IC da diferença [-0.8737, -0.2867], Holm 0.3672.
- optimized, ge11 com 0.9333 contra 1.0000, IC da diferença [-0.1333, +0.0000], Holm 1.0000.
- original_weights, ge11 com 0.9333 contra 1.0000, IC da diferença [-0.1333, +0.0000], Holm 1.0000.
- optimized, ge12 com 0.4667 contra 0.8400, IC da diferença [-0.4933, -0.2533], Holm 0.3672.
- original_weights, ge12 com 0.4333 contra 0.8400, IC da diferença [-0.6200, -0.2000], Holm 0.3672.

## Ablação na validação

Últimos 30 concursos avaliados. Diferenças positivas ao remover um grupo indicam melhora observada sem ele. Não estabelecem causalidade. A reversão inverte a frequência recente. O filtro experimental limita paridade a quantis históricos.

- apenas_pares com +0.00167 acertos por jogo e Holm 1.0000.
- correlation_only com -0.04800 acertos por jogo e Holm 1.0000.
- delay_only com +0.02300 acertos por jogo e Holm 1.0000.
- distribution_only com +0.09967 acertos por jogo e Holm 1.0000.
- diversificado com -0.03033 acertos por jogo e Holm 1.0000.
- estrutural com +0.01400 acertos por jogo e Holm 1.0000.
- historical_only com +0.14500 acertos por jogo e Holm 1.0000.
- pares_trios com +0.00133 acertos por jogo e Holm 1.0000.
- persistencia com +0.00000 acertos por jogo e Holm 1.0000.
- recent_only com -0.00267 acertos por jogo e Holm 1.0000.
- repetition_only com +0.05733 acertos por jogo e Holm 1.0000.
- reversao com +0.07033 acertos por jogo e Holm 1.0000.
- sem_correlation com +0.00533 acertos por jogo e Holm 1.0000.
- sem_distribution com -0.02333 acertos por jogo e Holm 1.0000.
- sem_exclusao com +0.00033 acertos por jogo e Holm 1.0000.
- sem_historical_frequency com -0.04600 acertos por jogo e Holm 1.0000.
- sem_recent_frequency com +0.00500 acertos por jogo e Holm 1.0000.
- sem_regularizacao com +0.00000 acertos por jogo e Holm 1.0000.
- sem_relative_delay com +0.05700 acertos por jogo e Holm 1.0000.
- sem_repetition com -0.01467 acertos por jogo e Holm 1.0000.

## Estabilidade exploratória

Os contrastes de validação variaram entre -0.0306 e +0.1602. Os recortes curtos por ano, semente, janela, tamanho de amostra e K não confirmam estabilidade.

Tempo nesta execução antes dos gráficos de 3.75 s. Pico do processo de 375.2 MiB. Resultados intermediários podem vir do cache.
