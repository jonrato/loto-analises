# Otimização STANDARD

Estudo `lotofacil-STANDARD-662302f2c33057a9`, trial 3. Objetivo pré-definido `excess`. O excesso médio usa como referência a média de acertos dos jogos aleatórios sem filtro, por concurso. O TPE otimiza só na validação. Pesos não negativos são normalizados após habilitação explícita dos grupos. O primeiro trial usa os pesos originais. A poda compara prefixos cronológicos iguais.

## Configuração congelada

- historical_frequency com peso 0.7473163
- recent_frequency com peso 0.2526837
- relative_delay com peso 0.0000000
- repetition com peso 0.0000000
- correlation com peso 0.0000000
- distribution com peso 0.0000000

Média na validação de 9.08600 acertos por jogo. A escolha entre trials pode superestimar o desempenho. As métricas secundárias não participam da escolha. A referência uniforme permanece disponível.

No teste a média foi 9.02135, variação de -0.06465 em relação à validação. Contraste de +0.01899 com IC [-0.07914, +0.11762] e Holm 1.00000. Não há evidência convincente de vantagem sobre a seleção uniforme. O teste permanece retrospectivo.

Foram concluídos 23 de 100 trials. A importância é o módulo da correlação de Spearman entre peso e objetivo nos trials completos. A dependência entre pesos e a poda limitam essa leitura.
