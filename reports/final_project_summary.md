# Lotofácil • síntese técnica e científica

## Decisão

Com o histórico até o concurso 3.857, **nenhuma estratégia demonstrou vantagem na média de acertos por jogo frente à seleção uniforme**. A aplicação mantém essa seleção como referência padrão e preserva os pesos originais. A escolha pelo Optuna continua experimental. Há diferenças de frequência no histórico e evidência desfavorável às carteiras ranqueadas em algumas métricas secundárias.

## Dados e aplicação

Foram validados 3.857 concursos de 29/09/2003 a 17/12/2026, com 57.855 dezenas, sem lacunas, IDs duplicados, dezenas repetidas dentro do concurso ou fora de 1 a 25. As 3.857 combinações eram distintas. Em 18/12/2026, a [consulta do último concurso](https://servicebus2.caixa.gov.br/portaldeloterias/api/lotofacil) e o [XLSX da CAIXA](https://servicebus3.caixa.gov.br/portaldeloterias/api/resultados/download?modalidade=Lotof%C3%A1cil) confirmaram o histórico disponível. A atualização encontrou zero novidades. A aplicação conservou a planilha e registrou a consulta. Os endereços externos podem mudar. O [portal oficial](https://loterias.caixa.gov.br/Paginas/lotofacil.aspx) permite obter a planilha para importação manual.

A CLI e as oito páginas do Streamlit compartilham os serviços Python. O fluxo passa por validação, matriz binária, análises, universo em máscaras de bits, filtros, ajuste dos seis grupos de características, ranking e diversificação opcional. O catálogo oferece duas regras aleatórias, pesos originais, iguais e conservadores, seis regras de grupo único, log-odds regularizadas, dois estudos congelados e importação YAML. O índice experimental serve para ordenação. O registro SQLite preserva configuração, semente, cortes, hashes, contribuições, jogos e controle. Os processos locais de pesquisa mantêm logs, estado, resultados e identificador próprio. O banco Optuna fica separado do histórico experimental.

## Auditoria

A referência supõe concursos independentes e uniformes, cada um com 15 dezenas distintas entre 25. As dezenas de um mesmo concurso são dependentes. A contagem de combinações é C(25,15) = 3.268.760. Para j dezenas fixas, a razão C(25−j,15−j)/C(25,15) fornece 0,6 para uma, 0,35 para duas e 91/460 para três. A covariância do par é −0,01, a correlação é −1/24 e o lift convencional esperado é 35/36. Uma correlação negativa pequena é compatível com amostragem sem reposição.

A soma ponderada dos indicadores, incluindo os termos de covariância cruzada, dá média 195 e variância 325 para a soma das dezenas. Para uma carteira unitária fixa, o número de acertos segue a hipergeométrica com média 9 e variância 1,5. O atraso em falhas antes da próxima aparição tem média 0,4/0,6 = 2/3. O teste independente em `tests/test_mathematical_audit.py` utiliza frações exatas, contagem combinatória, uma trajetória manual com censura e exemplos calculados de Holm e Benjamini–Hochberg.

Os testes de regressão cobrem regularização, normalização entre lotes, ajuste com prefixos, exclusão de dados futuros e chaves de cache. Cada previsão histórica precede seu alvo. O ajuste do Optuna recebe apenas o prefixo até a validação. A normalização usa referências ajustadas ao contexto e os parâmetros regularizados reduzem o efeito de contagens pequenas. Esses controles reduzem o risco de vazamento nos caminhos exercitados. A exploração prévia do histórico limita a independência da avaliação. Na revisão, reforçamos a sequência de IDs a partir de 1, limitamos alocação para IDs inválidos, separamos o corte por CSV e deixamos a diferença relativa indefinida quando a média de referência é zero.

## Evidências dos blocos anteriores

Os números a seguir vêm dos artefatos existentes. Os estudos completos foram preservados.

- **Uniformidade**. Estatística global 55,2492 com 24 graus de liberdade, p = 0,000290 e p ajustado = 0,002028. O desvio marginal não estabelece uma regra temporal. A análise de persistência não encontrou evidência após correção.
- **[Atrasos](delay_analysis_summary.md)**. Média observada 0,666993 e máximo completo 12. As 96.379 transições elegíveis comparam D[t] com X[t+1]. O prefixo desconhecido é excluído e os 25 intervalos finais contribuem até o ponto de censura. A sobrevivência resulta do produto dos complementos dos riscos. As 4.999 permutações de concursos inteiros preservam marginais e coocorrências. Após Holm, p global = 1 e agregado = 0,8. A pequena redução de Brier de 0,239995 para 0,239853 com frequências individuais foi medida na própria amostra.
- **[Repetições e associações](repetition_correlation_summary.md)**. A interseção consecutiva teve média 8,97251 e variância 1,49095, com p de aderência 0,2491. Dois pares diferiram da referência uniforme após Holm, 11–20 acima e 16–17 abaixo. Nenhum trio ou associação temporal entre dezenas distintas resistiu a Holm. Com marginais fixas os testes globais não rejeitaram a referência condicional. Essa simulação é exploratória e sua convergência não está garantida.
- **[Estrutura](structural_analysis_summary.md)**. Entre 60 testes, quinta coluna e final 0 apresentaram p ajustados de 0,0164 e 0,0235. Os efeitos são pequenos e os conjuntos se sobrepõem. Significância descritiva não implica melhora de previsão.

## Validação e teste retrospectivos

O treino inicial cobre 1–2.314, a validação 2.315–3.085 e o teste 3.086–3.857. O walk-forward reajustou com o passado disponível. FAST usou os últimos 30 alvos de cada fase e 10 mil candidatas por origem. STANDARD usou 2.886–3.085 e 3.658–3.857 com 100 mil candidatas por origem. Foram selecionados 100 jogos por carteira. A referência usa cinco sementes. A unidade de comparação pareada é o concurso. As sementes e os jogos sobrepostos não são réplicas independentes.

| Modo e fase | Uniforme | Original | Otimizada | Diferença otimizada − uniforme | IC 95% da diferença | p Holm |
|---|---:|---:|---:|---:|---:|---:|
| FAST teste | 8,99980 | 8,91567 | 8,95300 | −0,04680 | [−0,18774, +0,09654] | 1 |
| STANDARD validação | 8,99811 | 9,07530 | 9,08600 | +0,08789 | [−0,0330, +0,2045] | 1 |
| STANDARD teste | 9,00236 | 8,96720 | 9,02135 | +0,01899 | [−0,07915, +0,11762] | 1 |

O [FAST](FAST/optimization_summary.md) selecionou 43,66% de frequência histórica, 12,43% de recente e 43,91% de estrutura em 20 trials. O [STANDARD](STANDARD/optimization_summary.md) selecionou 74,73% de frequência histórica e 25,27% de recente em 100 trials, 23 completos e 77 podados. A seleção pelo excesso médio em validação pode inflar a estimativa. Os intervalos do teste incluem zero. As amostras dos dois modos se sobrepõem.

No [teste STANDARD](STANDARD/backtesting_summary.md), o melhor jogo teve em média 11,985 acertos na referência, 11,135 nos pesos originais e 11,225 nos otimizados. A frequência de pelo menos um jogo com 12 ou mais acertos foi 85,3%, 35% e 37%, respectivamente. As duas diferenças contra a referência foram desfavoráveis com p Holm de 0,0024 nessa família secundária. A sobreposição de jogos pode afetar extremos. Essas comparações não identificam uma causa. Os rankings amostrais não fornecem posto global exato.

## Execução verificada e pendências

O comando `.venv/bin/python main.py --block register --strategy original_weights --k 10 --seed 42` percorreu 3.268.760 candidatas e aprovou 3.264.903 após excluir o histórico. A geração levou 6,79 s e o comando 9,29 s com pico de aproximadamente 321 MiB. O registro `e363d2ba413445abbd5e908bab119be0` contém 10 jogos e 10 controles no corte 3.857 para o alvo 3.858. Ficou pendente. Os [jogos](../data/processed/exports/e363d2ba413445abbd5e908bab119be0/jogos.csv) e o [snapshot](../data/processed/exports/e363d2ba413445abbd5e908bab119be0/execucao.json) reproduzem a execução. Repetir o comando cria outro registro.

A suíte final passou com 148 testes em 19,68 s, sem avisos. A comparação do CSV e do JSON com o snapshot e o checksum no SQLite confirmou os 20 jogos exportados. O servidor local respondeu à verificação de saúde. As oito páginas foram exercitadas com Streamlit AppTest. Um backtest de três cortes com 500 candidatas terminou em 0,91 s no motor. A avaliação posterior, a falha de rede, a restauração e a retomada do Optuna foram testadas em ambientes isolados. O cache do universo ocupa cerca de 12,5 MiB, o de scoring 207 MiB e o de backtesting 2 GiB. Estudos e resultados em optimization ocupam 83 MiB. Registro e exportação ocupam cerca de 52 e 44 KiB. Esses valores dependem da máquina e do estado do cache.

Não executamos FULL, uma nova busca real de hiperparâmetros ou uma inspeção manual em múltiplos navegadores. Ainda falta acumular concursos prospectivos reais.

## Protocolo para resultados futuros

1. Antes do sorteio, fixe estratégia, horizonte, métrica primária, filtros, K, sequência de sementes e regra de comparação. Registre cada carteira com controle uniforme de igual tamanho e jogos distintos. Arquive os arquivos exportados.
2. Importe o XLSX oficial após a publicação. O sistema confere o histórico anterior, verifica checksums e grava a avaliação em separado. Para reprocessar pendências use `--block evaluate`.
3. Exija geração e registro anteriores à data do alvo em São Paulo. Na mesma data, sem horário oficial comprovado, classifique como anterioridade incerta. Alvos conhecidos ou datas posteriores são retrospectivos. Incompatibilidades de histórico ou integridade invalidam o registro. O relógio local e os hashes detectam apenas parte dos problemas e não certificam anterioridade de forma independente.
4. Preserve todas as avaliações, incluindo as negativas. Agregue por concurso, compare diferenças pareadas e corrija multiplicidade para várias estratégias. Não altere o protocolo em função de resultados parciais. Relate separadamente registros incertos, retrospectivos e inválidos.
