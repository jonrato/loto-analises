# Bloco 4 — Análise de atrasos

## Método

Foram analisados 3857 concursos e 96379 transições elegíveis. O código 0 na coluna dezena representa o agregado. D[t] conta ausências desde a última aparição e só é comparado com X[t+1]. O prefixo desconhecido e o último alvo são excluídos.

Para o atraso completo A, S(k) = P(A ≥ k) é o produto de 1 − hazard(j) para j < k. Há 25 intervalos finais censurados. Após c ausências, eles contribuem até j = c−1. A referência uniforme é 0,4 elevado a k. A mistura das curvas individuais usa o número de intervalos iniciados por dezena. O hazard de referência individual usa frequências históricas ponderadas pelas exposições da faixa.

A ausência de memória implica hazard constante por dezena. A cauda é reunida até alcançar 50 observações ou esgotar a série. A estatística soma n vezes o quadrado do desvio em relação à referência individual por faixa. O teste global soma as estatísticas das dezenas. O agregado combina contagens antes de calcular desvios.

Foram usadas 4999 permutações de concursos inteiros (semente 42). Cada réplica refaz atrasos e faixas e preserva as marginais e coocorrências. O p unilateral inclui a observação original no numerador e denominador. Holm controla a família de 27 testes com α = 0.05.

## Resultados

| Atraso | Elegíveis | Sucessos | Observado | Individual |
|---|---:|---:|---:|---:|
| 0 | 57840 | 34598 | 59.82% | 60.02% |
| 1 | 23236 | 13958 | 60.07% | 59.99% |
| 2 | 9275 | 5552 | 59.86% | 59.94% |
| 3 | 3722 | 2289 | 61.50% | 59.93% |
| 4 | 1433 | 906 | 63.22% | 59.87% |
| 5 | 527 | 333 | 63.19% | 59.88% |
| 6 | 194 | 107 | 55.15% | 59.77% |
| 7 | 87 | 52 | 59.77% | 59.78% |
| 8+ | 65 | 35 | 53.85% | 59.64% |

- Teste global com RMSE de 1.764 pontos percentuais, p = 0.0842 e p Holm = 1.0000.
- Teste agregado com RMSE de 0.644 pontos percentuais, p = 0.0330 e p Holm = 0.8000.
- Modelo uniforme com log loss 0.6730007, Brier 0.2399946 e RMSE por dezena e atraso sem agrupamento de 2.792 pontos percentuais.
- Modelo individual com log loss 0.6727050, Brier 0.2398527 e RMSE por dezena e atraso sem agrupamento de 2.525 pontos percentuais.

## Limitações e conclusão

Log loss e Brier menores indicam melhor ajuste marginal na própria amostra. As frequências usam todo o histórico e não houve validação preditiva fora da amostra. As permutações pressupõem ordem intercambiável e não testam uniformidade das marginais. Os intervalos de Wilson de 95% são pontuais e aproximados. Não incorporam dependência entre dezenas nem seleção da cauda e não fundamentam os testes. O agrupamento reduz a sensibilidade a efeitos raros.

Não foi detectada dependência significativa entre atraso e aparição seguinte após Holm. O resultado não prova independência nem justifica alterar pesos.
