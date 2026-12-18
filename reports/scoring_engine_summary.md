# Índices experimentais da Lotofácil

Ajuste até o concurso 3857. Estratégia de referência `original_weights`. Os índices ordenam candidatas. Não estimam chance de acerto e não estabelecem uma estratégia vencedora.

## Método

A normalização logistic usa uma amostra uniforme comum de 16384 máscaras com semente 42. Os resumos de features descrevem essa amostra. Componentes ausentes e constantes valem 0,5. A média interna ponderada de cada grupo precede a soma ponderada. A referência marginal soma log-odds regularizadas, sem hipótese de independência entre dezenas.

A frequência recente pondera janelas disponíveis, truncadas ao passado. Atrasos usam o último estado conhecido e transições com alvo observado no prefixo. A raridade geométrica não implica aumento do hazard. Repetições e padrões usam razões entre massas empíricas suavizadas e teóricas. Pares e trios usam médias de lifts corrigidos e regularizados. As direções e intensidades são hipóteses configuráveis.

## Redundância

- historical_frequency.regularized e log_odds.log_odds com r = 1.0000
- correlation.pair_lift e correlation.trio_lift com r = 0.9970

## Resultados descritivos

| Estratégia | Candidatas | Média | DP | Máximo | Score e ranking (s) |
|---|---:|---:|---:|---:|---:|
| filtered_random | 3264903 | 0.500206 | 0.288643 | 0.999999 | 0.0620 |
| equal_weights | 3264903 | 0.500796 | 0.096707 | 0.838137 | 0.0696 |
| original_weights | 3264903 | 0.500811 | 0.103648 | 0.851038 | 0.0427 |
| historical_only | 3264903 | 0.498197 | 0.210730 | 0.976974 | 0.0207 |
| recent_only | 3264903 | 0.500434 | 0.209812 | 0.979017 | 0.0295 |
| delay_only | 3264903 | 0.500644 | 0.212033 | 0.945602 | 0.0235 |
| repetition_only | 3264903 | 0.502934 | 0.187316 | 1.000000 | 0.0218 |
| correlation_only | 3264903 | 0.500561 | 0.163171 | 0.966911 | 0.0286 |
| distribution_only | 3264903 | 0.502008 | 0.068012 | 0.775868 | 0.0347 |
| conservative | 3264903 | 0.499757 | 0.126692 | 0.887138 | 0.0322 |
| regularized_marginal | 3264903 | 0.498202 | 0.210731 | 0.976866 | 0.0215 |
| random_baseline | 3268760 | 0.500206 | 0.288643 | 0.999999 | 0.0486 |

Filtros disponíveis no corte: `{"exclude_previous_draws": {"distintas": 3857, "duplicadas": 0}}`. O CSV registra os filtros por estratégia. A referência aleatória pura ignora os filtros.

Primeira seleção da referência com índice 0.85103795 e dezenas 01 04 05 08 10 11 13 14 15 16 20 21 23 24 25. O percentil usa posto médio dos empates. A sobreposição considera o ranking anterior à diversificação. A seleção gulosa pode retornar menos combinações que o pedido. Diversificar altera a cobertura conjunta, sem aumentar a probabilidade individual.

Empates no máximo, com desempate deterministic

- delay_only com 3000 candidatas
- repetition_only com 149 candidatas

Interseções com a referência no top 100

- filtered_random com 0 em comum
- equal_weights com 62 em comum
- historical_only com 0 em comum
- recent_only com 0 em comum
- delay_only com 0 em comum
- repetition_only com 0 em comum
- correlation_only com 0 em comum
- distribution_only com 0 em comum
- conservative com 17 em comum
- regularized_marginal com 0 em comum
- random_baseline com 0 em comum

## Desempenho e limites

Execução local em 4.662 s, pico residente de 523.7 MiB. Leituras de cache estático validadas por SHA-256 — 101. Os tempos por estratégia excluem a extração compartilhada e incluem a explicação das selecionadas. O CSV de benchmarks separa ajuste, lotes e execução. Não houve validação fora da amostra, otimização de pesos nem estimativa de retorno financeiro.
