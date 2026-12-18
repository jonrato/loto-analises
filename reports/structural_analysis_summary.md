# Estrutura das combinações da Lotofácil

Analisamos 3857 concursos até o concurso 3857 e as 3268760 combinações equiprováveis de 15 entre 25. As referências são exatas.

## Método

Para contagens em conjuntos fixos usamos a hipergeométrica e para ocupações conjuntas sua versão multivariada. A soma foi calculada por programação dinâmica sobre cardinalidade e soma parcial. Para uma distância g entre dezenas ordenadas, a massa é C(25−g,14)/C(25,15). Os outros padrões foram enumerados em lotes de até 16384 combinações. O CSV teórico identifica cada método.

Cada código de ocupação conjunta tem cinco dígitos em ordem, incluindo zeros iniciais. O centro usa coordenadas de 1 a 5 e a dispersão é a média das distâncias quadráticas ao centro. Componentes usam quatro vizinhos. Pares diagonais incluem ambas as direções. Sequências incluem isoladas e atravessam a mudança de linha. Fibonacci inclui o 1 uma vez.

Pearson testa uma categoria por concurso sob sorteios independentes. Agrupamos categorias vizinhas na ordem do suporte até expectativa mínima de 5, unindo a sobra ao último grupo. Os resíduos usam variância binomial antes do agrupamento. Para os 14 intervalos dependentes por concurso incorporamos a covariância entre duas lacunas na variância das contagens. O histograma agregado de intervalos e as janelas sobrepostas são descritivos.

Holm controla a família de 60 testes com α = 0.05. BH é exploratório devido à dependência dos padrões. TV e Jensen–Shannon em bits usam o suporte completo. O w de Cohen usa as classes agrupadas. Variâncias são populacionais e a moda em caso de empate é a menor categoria.

## Comparações selecionadas

| Medida | Média observada | Média uniforme | TV | JS (bits) | w | p | Holm |
|---|---:|---:|---:|---:|---:|---:|---:|
| pares | 7.1908 | 7.2000 | 0.00962 | 0.000191 | 0.0269 | 0.90304 | 1 |
| soma | 195.1579 | 195.0000 | 0.06951 | 0.007079 | 0.1692 | 0.0923455 | 1 |
| moldura | 9.6404 | 9.6000 | 0.01930 | 0.000667 | 0.0586 | 0.0663869 | 1 |
| miolo | 5.3596 | 5.4000 | 0.01930 | 0.000667 | 0.0586 | 0.0663869 | 1 |
| diagonal_principal | 3.0218 | 3.0000 | 0.01073 | 0.000362 | 0.0423 | 0.229041 | 1 |
| diagonal_secundaria | 2.9912 | 3.0000 | 0.01123 | 0.000126 | 0.0266 | 0.742605 | 1 |
| componentes | 2.7944 | 2.7642 | 0.01801 | 0.000312 | 0.0399 | 0.40916 | 1 |
| sequencias | 6.6352 | 6.6000 | 0.02094 | 0.000907 | 0.0550 | 0.112383 | 1 |
| maior_sequencia | 4.9261 | 5.0029 | 0.02268 | 0.001197 | 0.0714 | 0.0201652 | 1 |
| media_intervalos | 1.6277 | 1.6250 | 0.01437 | 0.000282 | 0.0348 | 0.699399 | 1 |
| coluna_5 | 3.0674 | 3.0000 | 0.03310 | 0.001123 | 0.0780 | 0.000273321 | 0.0163993 |
| final_0 | 1.2432 | 1.2000 | 0.02672 | 0.000738 | 0.0637 | 0.000398412 | 0.0235063 |

A soma variou de 133 a 257, com mediana 195, moda 192 e variância 317.5024 frente a 325.

## Resultados após Holm (2 rejeições)

- coluna_5 com w = 0.0780 e p ajustado = 0.0163993.
- final_0 com w = 0.0637 e p ajustado = 0.0235063.

O final 0 reúne 10 e 20, ambas na quinta coluna (5, 10, 15, 20 e 25). Esses resultados se sobrepõem e podem refletir diferenças marginais entre dezenas.

Os demais testes não rejeitaram a referência uniforme após Holm. Isso não prova uniformidade. As leis são exatas, mas os p-valores de Pearson são assintóticos. A TV tende a crescer em suportes grandes e esparsos, como as ocupações conjuntas.

## Uso futuro

A extração aceita lotes ou máscaras uint32. O ajuste por prefixo fornece massas históricas e teóricas, razão entre elas, raridade em bits e desvios das médias por padrão. Uma categoria frequente contém mais combinações e não aumenta a probabilidade individual sob uniformidade. Não somamos probabilidades dependentes. Propriedades aritméticas e espaciais são exploratórias. Backtesting temporal futuro poderá avaliar a estabilidade das razões e seu ganho fora da amostra com ajuste restrito ao passado.
