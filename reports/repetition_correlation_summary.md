# Repetições e correlações • 3857 concursos até 3857

<!-- bloco -->
## Repetições

Cada janela de w concursos contém w−1 comparações consecutivas. Moda mínima em empates e
variância populacional. O modelo A (uniforme independente) implica uma hipergeométrica
de suporte 5 a 15, média 9 e variância 1,5. Sob A, para cada lag, as interseções
formam cadeias com a mesma lei condicional para qualquer concurso anterior.

No modelo C (histórico), a média foi 8.97251, variância 1.49095,
mediana 9 e moda 9. A probabilidade de aparecer após presença foi
59.817% e após ausência 60.275% (dezena 0 agrega exposições).

No lag 1, Pearson com classes esperadas agrupadas até pelo menos cinco observações
deu χ² = 9.0498 (7 gl), p = 0.249101, Holm = 1,
w de Cohen = 0.0484 e distância de variação total sem agrupamento = 0.0185.
Sob B, 4999 permutações de linhas preservaram todas as dezenas
e coocorrências. A diferença da média frente a 9.00203 foi -0.02952
(p bilateral = 0.1324, Holm = 1).

Lags significativos por Holm em famílias separadas de 20 testes
- Aderência a A — nenhum
- Médias sob B — nenhum


Semente 42, α = 0.05. Execução de 18/12/2026 14h51.

<!-- bloco -->
## Associações

O modelo C é o histórico observado. No modelo A, cada concurso uniforme independente
tem 15 dezenas entre 25. A coocorrência esperada é 0,35 para pares e 0,35 × 13/23
para trios. Phi esperado é −1/24 para pares, P(A|B) = 14/24 e lift = 35/36.
Dividimos o lift convencional pelo lift teórico de cada ordem. Os resíduos usam
o desvio padrão binomial. Testes binomiais exatos bilaterais comparam frequências
conjuntas com A e também respondem a desvios marginais.

### Famílias contemporâneas

- Pares (300) com 2 por Holm e 6 por BH.
  - 11–20 com 1470 ocorrências, desvio +8.89%, lift corrigido 1.0236, Holm 0.0175568.
  - 16–17 com 1236 ocorrências, desvio -8.44%, lift corrigido 0.9796, Holm 0.033054.
  - Extremo mínimo em 16–17 com 1236 ocorrências frente a 1349.95 e resíduo -3.847.
  - Extremo máximo em 11–20 com 1470 ocorrências frente a 1349.95 e resíduo +4.053.
- Trios (2300) com 0 por Holm e 3 por BH.
  - Extremo mínimo em 8–16–17 com 668 ocorrências frente a 763.02 e resíduo -3.841.
  - Extremo máximo em 10–20–25 com 868 ocorrências frente a 763.02 e resíduo +4.244.

### Testes globais contemporâneos

Comparamos média dos quadrados e máximo absoluto dos resíduos de A em cada ordem.
Usamos 999 históricos uniformes e 199 matrizes
sob B, referência condicional com marginais individuais distintas e tamanho fixo.
Cada rodada pareia concursos aleatoriamente e troca presenças exclusivas em blocos 2×2.
Verificamos as duas margens a cada amostra após 40 rodadas iniciais e
10 entre amostras. A autocorrelação de lag 1 dos resumos avalia a mistura
parcialmente. Uma cadeia curta não garante convergência, portanto B é exploratório.
Cada modelo tem sua própria família de quatro testes de cauda superior.

| Modelo | Grupo | Medida | Observado | Média simulada | Autocorr. | p | Holm |
|---|---|---|---:|---:|---:|---:|---:|
| A | pares | media_z2 | 1.9544 | 1.0114 | 0.004 | 0.00200 | 0.00800 |
| A | pares | max_abs_z | 4.0527 | 2.9890 | 0.008 | 0.02100 | 0.04200 |
| A | trios | media_z2 | 1.6702 | 1.0090 | -0.003 | 0.00400 | 0.01200 |
| A | trios | max_abs_z | 4.2435 | 3.5326 | 0.036 | 0.05400 | 0.05400 |
| B | pares | media_z2 | 1.9544 | 1.9716 | -0.020 | 0.81500 | 1.00000 |
| B | pares | max_abs_z | 4.0527 | 4.0859 | 0.021 | 0.49000 | 1.00000 |
| B | trios | media_z2 | 1.6702 | 1.6954 | -0.014 | 0.79500 | 1.00000 |
| B | trios | max_abs_z | 4.2435 | 4.4344 | 0.169 | 0.69000 | 1.00000 |

### Dependência temporal

Em 2400 direções e lags combinados, comparamos |Phi| com 49999
permutações de concursos completos. A linha A antecede a coluna B. As margens usam
os recortes alinhados e a diagonal de autocorrelação foi excluída. As matrizes estão
em formato longo por lag, A e B. Encontramos 0 associações por Holm
e 0 por BH. O maior |Phi| ocorreu em 18 → 21
no lag 2, com Phi +0.0547, diferença de +2.221
pontos percentuais e Holm 1.00000.

### Síntese dos modelos

Sob A, 3 de quatro testes globais rejeitaram a referência após Holm.

Sob B, 0 de quatro testes globais rejeitaram a referência após Holm.
Os desvios globais frente à uniformidade são compatíveis com heterogeneidade das frequências individuais. A comparação exploratória com margens fixas não estabelece uma interação específica entre dezenas.

Não houve evidência temporal significativa entre dezenas distintas nos lags testados após Holm.

Semente 42, α = 0.05. Execução de 18/12/2026 14h52.

<!-- bloco -->
## Interpretação e limitações

Holm é a referência confirmatória por família. Benjamini–Hochberg (BH) é exploratório,
pois a dependência entre testes pode invalidar seu controle de falsos descobrimentos.
As simulações usam (excedências + 1)/(réplicas + 1) e têm precisão finita.
As permutações pressupõem ordem intercambiável. Associações frente ao modelo uniforme
não isolam interação além das marginais. A ausência de rejeição não prova independência.

Contagem e frequência histórica de repetições, médias de lifts corrigidos e diferenças
temporais podem ser investigadas como features. O ajuste deve usar só concursos anteriores
ao alvo. Nenhum ganho preditivo ou direção de peso foi estabelecido.
