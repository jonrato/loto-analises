# Otimização FAST

Estudo `lotofacil-FAST-e3057ffe06d759c9`, trial 19. Objetivo pré-definido `excess`. O excesso médio usa como referência a média de acertos dos jogos aleatórios sem filtro, por concurso. O TPE otimiza só na validação. Pesos não negativos são normalizados após habilitação explícita dos grupos. O primeiro trial usa os pesos originais. A poda compara prefixos cronológicos iguais.

## Configuração congelada

- historical_frequency com peso 0.4366260
- recent_frequency com peso 0.1242846
- relative_delay com peso 0.0000000
- repetition com peso 0.0000000
- correlation com peso 0.0000000
- distribution com peso 0.4390894

Média na validação de 9.13833 acertos por jogo. A escolha entre trials pode superestimar o desempenho. As métricas secundárias não participam da escolha. A referência uniforme permanece disponível.

No teste a média foi 8.95300, variação de -0.18533 em relação à validação. Contraste de -0.04680 com IC [-0.18774, +0.09654] e Holm 1.00000. Não há evidência convincente de vantagem sobre a seleção uniforme. O teste permanece retrospectivo.

Foram concluídos 18 de 20 trials. A importância é o módulo da correlação de Spearman entre peso e objetivo nos trials completos. A dependência entre pesos e a poda limitam essa leitura.
