# Lotofácil • laboratório local e nuvem

O projeto investiga uniformidade, memória temporal, atrasos, repetições, associações e estrutura dos sorteios. Compara regras de seleção com controles uniformes. **A referência padrão é aleatória uniforme.** O score ordena candidatas e não estima probabilidade de premiação. Consulte o [relatório técnico e científico](reports/final_project_summary.md).

A interface (`app.py`) roda em **LOCAL** (todas as funções) ou **CLOUD** (consultas e relatórios, sem tarefas pesadas). O deploy gratuito no Streamlit Community Cloud está em [DEPLOY.md](DEPLOY.md). Configure `LOTOFACIL_MODE=CLOUD` ou o secret homônimo. Sem essa variável o modo é LOCAL.

## Instalação e início rápido

Execute na raiz do projeto. Ambiente compatível com Linux e Python 3.12 (Streamlit Community Cloud) e com Python 3.13 local. O bloqueio de arquivos usa `fcntl` de sistemas Unix. Use Python nativo da arquitetura. A instalação inclui NumPy, pandas, SciPy, scikit-learn, openpyxl, Matplotlib, Seaborn, PyYAML, Optuna, Streamlit, Requests, tqdm e pytest. SQLite integra o Python.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --block validate
.venv/bin/streamlit run app.py
```

Acesse [a interface local](http://127.0.0.1:8501). Pare com Ctrl+C. Reinicie após editar o código. Se faltar o histórico, faça a importação antes de validar ou abra diretamente **Dados e configurações**. A rede só é necessária para adquirir os dados oficiais, instalar dependências ou publicar na nuvem.

```sh
LOTOFACIL_MODE=CLOUD .venv/bin/streamlit run app.py
```

No CLOUD a sessão é temporária. Importe e baixe o XLSX atualizado pela interface. Alterações só no disco da nuvem podem ser perdidas. Para persistir a base oficial, versionar `data/raw/Lotofacil.xlsx` e seguir [DEPLOY.md](DEPLOY.md).

## Home • consultas rápidas

A aplicação abre na **Home**, antes do Dashboard. A consulta inicial usa os últimos 30 concursos e as cinco dezenas mais frequentes. Selecione 5, 10, 20, 30, 50, 100, 200 ou 500 concursos, todo o histórico ou uma quantidade inteira de 1 até o total disponível. O cabeçalho mostra os concursos e as datas efetivamente usados. Quando um intervalo predefinido excede o histórico, a consulta usa toda a base disponível.

- **Ranking de dezenas** permite escolher de 1 a 25 posições e alternar entre as maiores e menores frequências. Em empates, a menor dezena vem primeiro.
- **Frequências** exibe as 25 dezenas, gráfico com referência de 60%, mapa de calor 5×5 e exportação CSV na ordem selecionada. Para X concursos, a diferença é aparições menos 0,6 × X. O desvio absoluto é o módulo dessa diferença. O desvio em pontos percentuais preserva o sinal. O atraso atual e o último concurso com aparição consultam todo o histórico até o último resultado, mesmo quando a janela é curta.
- **Analisador de sequência** aceita de 1 a 25 dezenas distintas. Digite, por exemplo, `01 02,04;05-06` e pressione Enter ou marque o volante. Use **Carregar último concurso** para comparar o último resultado com os anteriores. O próprio último concurso pertence ao intervalo e contribui com uma coincidência exata nessa consulta. A soma das aparições individuais equivale à soma das interseções com os concursos. A ocorrência integral exige todas as dezenas juntas.
- **Ocorrências históricas** sempre consulta a base completa. Com 15 dezenas busca a combinação exata. Com menos de 15 busca concursos que contenham o subconjunto. Com mais de 15, somente as coincidências parciais são possíveis.

A porcentagem de coincidência divide a interseção pelo tamanho da seleção. O filtro de coincidências restringe o gráfico temporal e a tabela detalhada. O resumo e a distribuição usam todo o período selecionado. Para m dezenas, a hipergeométrica tem suporte de max(0, m − 10) até min(m, 15) e média 15m/25. Escolher uma sequência após examinar sorteios passados limita a interpretação à descrição histórica.

Os módulos `src/home.py` e `src/ui_home.py` usam a matriz binária e as máscaras do histórico validado. O cache da Home depende dos dados recebidos. Estas consultas dispensam geração do universo, scoring, backtesting e Optuna. Execute `.venv/bin/python -m pytest tests/test_home.py -q` para testar a página.

## Fluxo de trabalho

1. Em **Dados e configurações**, importe a planilha completa do [portal da CAIXA](https://loterias.caixa.gov.br/Paginas/lotofacil.aspx), aba `LOTOFÁCIL`, colunas `Concurso`, `Data Sorteio` e `Bola1` a `Bola15`. O destino padrão é `data/raw/Lotofacil.xlsx`. A consulta ao último concurso e o download são ações separadas.
2. Consulte **Dashboard** e **Análises estatísticas**. A janela afeta o resumo dinâmico. Os gráficos e testes salvos dependem da última execução de cada bloco. Atualizar o XLSX não repete estudos.
3. Compare **Estratégias e pesos**. Importe um `best_strategy.yaml` compatível ou salve um novo nome. Os seis grupos em ordem são frequência histórica, frequência recente, atraso, repetição, correlação e distribuição. Os pesos devem somar 100%. A normalização é explícita. Alterar uma configuração não transfere a evidência da original.
4. No **Gerador experimental**, escolha universo, K, janela, filtros e semente. Confira o volante, posto, contribuições e características. Clique em registrar para preservar a carteira e seu controle. Baixe CSV e JSON. Uma nova geração recebe outro ID.
5. Em **Backtesting** e **Otimização**, examine primeiro os estudos salvos. Para iniciar uma tarefa, selecione o intervalo de validação, confira a estimativa e confirme. Use um nome novo para outro estudo. Consulte andamento, logs, resultados e cancelamento em Tarefas locais. A atualização da página não dispara a tarefa. Para retomar, repita os parâmetros e o nome. Aguarde o fim da tarefa antes de alterar a base.
6. Após a publicação, atualize a planilha. Em **Histórico experimental**, confira as duas carteiras e exporte o histórico. Geração e registro devem preceder o dia do sorteio em São Paulo para a classificação prospectiva local. No mesmo dia, a anterioridade é incerta. Registros posteriores ou com alvo já conhecido são retrospectivos. A data local e os checksums não constituem prova independente. Arquive as configurações antes da divulgação e mantenha também resultados negativos.

## CLI

Os exemplos usam caminhos relativos à raiz. Para importar manualmente substitua o caminho pelo da planilha completa. Escolha entre importação e download.

```sh
.venv/bin/python main.py --help
.venv/bin/python main.py --block update --xlsx ~/Downloads/Lotofacil.xlsx
.venv/bin/python main.py --block check
.venv/bin/python main.py --block update --download
.venv/bin/python main.py --block validate
.venv/bin/python main.py --block strategies
.venv/bin/python main.py --block generate --sample 10000 --k 10 --seed 42
.venv/bin/python main.py --block generate --strategy original_weights --window 500 --weights .3 .2 .1 .1 .1 .2
.venv/bin/python main.py --block register --strategy original_weights --k 10 --seed 42
.venv/bin/python main.py --block evaluate
.venv/bin/python main.py --block history --target 3858
.venv/bin/python main.py --block history --status pendente --output pendentes.json
```

Sem `--sample` o gerador usa o universo completo. `--filters` aceita o objeto JSON correspondente à seção filters e `--diversify` aceita ajustes JSON, por exemplo `'{"enabled":true,"max_shared":12}'` em uma estratégia ponderada. A janela delimita também o histórico dos filtros. Scores e posições amostrais dependem da amostra. O controle usa K jogos distintos de todo o universo, com gerador separado e sem filtros. Fixar a mesma semente pode repetir o controle em várias execuções. Para novos alvos, predefina uma sequência de sementes.

```sh
.venv/bin/python main.py --block frequency
.venv/bin/python main.py --block randomness
.venv/bin/python main.py --block 4
.venv/bin/python main.py --block 5
.venv/bin/python main.py --block 6
.venv/bin/python main.py --block universe
.venv/bin/python main.py --block filters
.venv/bin/python main.py --block scoring --strategy original_weights
.venv/bin/python main.py --block backtest --mode FAST
.venv/bin/python main.py --block optimize --mode FAST --study novo_experimento --trials 20
.venv/bin/python main.py --block benchmarks
.venv/bin/python -m pytest -q
```

Sem `--block`, o pipeline completo inclui análises e estudos conforme `config.yaml`. Os comandos legados podem atualizar relatórios de mesmo nome. Arquive versões anteriores ou use tarefas da interface com resultados separados. FULL pode exigir muitas horas e espaço em disco.

## Arquitetura, armazenamento e recuperação

- `app.py`, `src/ui.py` e `src/ui_research.py` compõem a aplicação. `main.py` e `src/local_cli.py` usam os mesmos serviços Python. `src/tasks.py` executa subprocessos com arquivos de entrada, estado, log e resultados em `data/processed/tasks/<id>`.
- `data_updater` usa o carregador e o validador. Verifica todos os concursos anteriores por ID, data e dezenas, bloqueia divergências e reduções, salva backup antes da troca atômica e registra a origem em `data/backups/updates.jsonl`. O painel verifica SHA-256 ao recuperar backups. Guarde cópias independentes do XLSX, de `config.yaml`, das estratégias e dos bancos SQLite com a aplicação parada.
- `strategies` e `predictor` integram filtros, features, ranking e diversificação. Configurações locais ficam em `data/processed/strategies` e `ui_settings.json`. `prediction_registry` mantém snapshots e avaliações separados em `data/processed/predictions.sqlite3`. A CLI escreve em `data/processed/exports/<id>`. Para obter acertos posteriores, exporte novamente pelo histórico.
- Dados e tabelas da interface usam cache por arquivo e versão. O universo é um recurso estático reutilizável. Features e origens temporais dependem de parâmetros e prefixos históricos. Limpe somente os caches desejados após confirmação. A limpeza não remove estudos ou registros. Relatórios antigos não são recalculados automaticamente.
- Se a CAIXA estiver indisponível, use o XLSX manual. Se houver divergência, confira a origem antes de prosseguir. Se faltar espaço, use FAST ou reduza a amostra e o período. Para poucas candidatas, revise K, limites e diversidade. Se a porta estiver ocupada, use `--server.port 8502`. Se o Matplotlib não puder escrever em seu diretório, defina `export MPLCONFIGDIR="$TMPDIR/loto-mpl"`. Se faltar um gráfico, execute o bloco correspondente. Falhas após a troca da planilha permitem repetir `--block evaluate` sem duplicar avaliações.


## Bloco 7 — Combinações e filtros

Execute `.venv/bin/python main.py --block 7` para gerar ou validar o cache,
aplicar as regras, medir cobertura e executar os benchmarks. Para uma etapa
isolada use `--block universe`, `--block filters`, `--block coverage` ou
`--block benchmarks`. O relatório Markdown descreve as etapas da última
execução. Com `combinations.save_approved: true`, o pipeline também grava
`data/processed/approved_combinations.npy`. Os CSVs de auditoria trazem os
limites usados e os efeitos sequenciais e isolados.

O padrão experimental exclui apenas combinações já vistas. Para desativar essa
hipótese, use `filters.exclude_previous_draws: false`. Uma combinação passada
continua equiprovável sob sorteios independentes uniformes. Os testes estruturais
são opcionais. A configuração abaixo ilustra a sintaxe de duas entradas de
`filters.limits`, sem recomendar faixas de seleção.

```yaml
pares: {enabled: true, mode: fixed, min: 5, max: 10}
soma: {enabled: true, mode: adaptive, window: 100, lower: 0.05, upper: 0.95}
```

O modo fixo inclui as extremidades. O adaptativo herda opções de
`filters.adaptive`. A janela nula usa todo o passado disponível. Janelas
maiores que o prefixo usam o prefixo inteiro. O ajuste usa quantis lineares,
piso no limite inferior e teto no superior. Para linhas e colunas o ajuste
é por posição. Repetições usam somente transições internas à janela. A cobertura
adaptativa começa após `combinations.coverage.min_history` concursos. A fração
preservada só pela exclusão histórica é exata. Havendo regras adicionais, a
fração conjunta é estimada com a mesma amostra uniforme em cada data.

O motor aceita históricos diferentes sem reconstruir o universo. O exemplo
abaixo considera que `matrix` contém concursos em ordem cronológica, `config`
é o YAML carregado e `t` é a posição do alvo, iniciando em zero.

```python
from src.combinations import binary_to_masks, load_universe
from src.filters import fit_pipeline
from src.distributions import extract_features

universe = load_universe()
past = binary_to_masks(matrix[:t])
pipe = fit_pipeline(past, config["filters"])
for masks in pipe.approved_batches(universe, config["combinations"]["batch_size"]):
    features = extract_features(masks, bitmask=True)
```

`top_scored` em `src.combinations` recebe um iterador de lotes
`(mascaras, valores_externos)` e devolve os maiores valores ligados às
máscaras. O motor não atribui pontuações. Para executar apenas testes
leves use `.venv/bin/python -m pytest -m "not integration and not performance"`.

## Bloco 8 — Índices experimentais

Execute `.venv/bin/python main.py --block 8` para comparar o registro inteiro,
ou acrescente `--strategy original_weights` para restringir a execução.
Os blocos `features`, `scoring`, `ranking`, `compare` e `score-benchmarks`
executam respectivamente calibração, pontuação, ranking, comparação e
medições. Cada etapa atualiza os relatórios correspondentes. A opção
`scoring.save_scores` grava pares estruturados mask/score em NPY por
estratégia e identificador de contexto. Os caches estáticos têm checksum
e versão. As estatísticas temporais são ajustadas a cada execução.

```python
from src.scoring import ScoringEngine
from src.combinations import load_universe

engine = ScoringEngine(config, "original_weights").fit(matrix, stop=t)
masks, scores = engine.rank(load_universe(), k=100)
detail = engine.explain(masks[0])
```

O corte t exclui a linha t e as posteriores. A matriz deve estar ordenada
a partir do concurso 1. O ajuste usa a janela disponível quando o histórico
é curto. A entrada de score, rank e explain usa máscaras uint32. A API
`score` pontua diretamente as máscaras fornecidas. A API `rank` filtra antes
de pontuar e guarda os scores da última chamada para `top_k`. Para uso em lotes
com filtros explícitos, consuma `engine.pipeline.approved_batches(...)`.
Use `engine.extractor.transform(masks)` para valores brutos, e
`engine.transform(masks)` para médias internas normalizadas.

### Configuração das hipóteses

Os pesos de uma nova entrada em `scoring.strategies` seguem a ordem
histórica, recente, atrasos, repetições, correlação e estrutura. Por exemplo,
`mixed: {weights: [0.5, 0.5, 0, 0, 0, 0]}`. A opção `filtered: false`
desativa os filtros para a estratégia. As referências aleatórias usam as
mesmas prioridades pseudoaleatórias por máscara e semente. Portanto podem
coincidir quando a filtragem é pequena.

Em `internal_weights`, cada chave habilita uma medida e recebe peso interno
relativo. Use zero para desligar a medida. A opção `directions` é comum à
execução, com +1 direto, −1 invertido e 0 neutro. Por exemplo,
`directions: {weighted_recent: -1, relative: 0}` investiga reversão recente
com atrasos neutros. Valores ausentes ou constantes contribuem com 0,5.

| Grupo | Medidas disponíveis |
|---|---|
| Histórico | absolute, frequency, deviation, historical_z, regularized, log_odds |
| Recente | rate_10, recent_z_10, delta_10 e análogas por janela, trend, ema, weighted_recent |
| Atrasos | delay, relative, delay_z, survival, rarity, empirical_hazard, hazard, hazard_delta |
| Repetições | repeat_count_1, repeat_empirical_1, repeat_theory_1, repeat_ratio_1, repeat_residual_1 e análogas por lag, after_hit, after_miss |
| Associações | pair_count, pair_frequency, pair_lift, pair_raw_lift, pair_residual, pair_phi, equivalentes trio_ exceto phi, temporal |
| Estrutura | parity, sum, rows, columns, border, sequences, adjacency, gaps, ranges, arithmetic, digits, spatial |

Para medidas por dezena, o sufixo opcional é `__mean`, `__sum`, `__min`,
`__max` ou `__std`. O padrão é média, exceto log_odds que usa soma.
A tendência compara a primeira e a última janela. Atraso relativo e z usam
a geométrica uniforme. O hazard suavizado recua para a marginal em estados
sem suporte. Atraso desconhecido permanece ausente. A correlação temporal
usa o concurso anterior, excluindo autocorrelação. Os grupos estruturais
usam médias de razões suavizadas; pares/ímpares e moldura/miolo compartilham
a mesma informação, por isso basta um representante. Os quatro grupos
complementares também respeitam `structural.groups`.

As normalizações são `logistic` (sigmoide do z-score), `minmax`, `zscore`
(z truncado a ±3 e remapeado), `robust` (mediana ±2 intervalos interquartis)
e `percentile` (posto médio). Quantis opcionais de corte usam a amostra
uniforme comum. Os resumos das features descrevem essa amostra e os resumos
das estratégias usam todas as candidatas consideradas.

A diversificação opcional é gulosa no pool configurado do ranking decrescente.
A diversidade é a menor distância de Hamming dividida por 20. A penalidade
usa a maior fração compartilhada com uma seleção anterior. O relatório
preserva posição e índice originais. Nenhum desses índices estima probabilidade
de premiação.

## Bloco 9 — Avaliação retrospectiva e Optuna

O comando completo executa a validação walk-forward, congela a estratégia,
avalia o teste, mede ablações na validação e gera relatórios. Os modos usam
respectivamente 30 e 200 alvos **por fase**, a partir do fim dos intervalos
cronológicos. Na execução documentada a ablação STANDARD usa os últimos
30 alvos da validação. O padrão é uma origem nova por concurso.

```sh
.venv/bin/python main.py --block 9 --mode FAST
.venv/bin/python main.py --block 9 --mode STANDARD --ablation-draws 30
.venv/bin/python main.py --block backtest --mode FAST --start 3056 --end 3085 --k 100 --seed 42
.venv/bin/python main.py --block bt-compare --strategies recent_only,delay_only
.venv/bin/python main.py --block ablation --mode FAST
.venv/bin/python main.py --block optimize --mode FAST --study lotofacil --trials 20
.venv/bin/python main.py --block final --mode FAST --study lotofacil
.venv/bin/python main.py --block robustness --mode FAST --study lotofacil
.venv/bin/python main.py --block studies
.venv/bin/python main.py --block bt-benchmarks
```

A seleção de estratégias mantém as referências aleatórias e os pesos originais.
As etapas de backtesting isolado, ablação e otimização usam a validação.
O teste fica reservado a `final` e à etapa final do bloco completo. Os
intervalos da CLI são inclusivos em números de concurso e são intersectados
com cada fase. Para avaliar só uma faixa de teste use `final`. Para a avaliação prospectiva, registre as carteiras antes da publicação pelo comando `register`. Restringir o intervalo de `final` após a atualização continua sendo uma avaliação retrospectiva. O conjunto retrospectivo
já foi examinado nos blocos de exploração.

Ajuste `backtesting.window` para `rolling` e use `rolling_size` para limitar
o prefixo. `expanding` começa no concurso 1. `refit_every` congela o contexto
e os filtros entre reajustes. A coluna corte indica a última origem usada.
A unidade estatística é o concurso. Os 100 jogos de uma carteira e as cinco
sementes não são réplicas independentes. A comparação primária usa a média
por jogo. As comparações de melhor jogo e indicadores ≥11 e ≥12 são
exploratórias, cada uma com sua própria família de Holm. Nos modos por
amostragem, o alvo recebe score diagnóstico separado e percentil aproximado.
Resultados filtrados têm percentil zero para a avaliação conjunta. O MRR e o
posto exato ficam em branco fora de FULL. As frequências n5 a n15 são
contagens por carteira e ge11 a ge15 indicam pelo menos um jogo na faixa ou
acima. A distribuição agrega todos os jogos e identifica a média por concurso.

A opção `backtesting.optimization.objective` admite `excess` (média menos a
referência aleatória comum), `mean`, `best`, `ge11`, `ge12`, `percentile`,
`relative` e `composite`. O composto soma ao excesso 0,1 × (melhor − 9)
e 0,1 × indicador de ≥12. A lista `optional` pode incluir `windows`,
`regularization`, `direction`, `window`, `normalization`, `diversification`
e `filters`. O padrão ajusta somente os seis pesos. A importância marginal
é descritiva e sensível à poda e à restrição de soma.

Para retomar um estudo interrompido repita o comando de otimização com a
mesma configuração. O número de trials é um total, incluindo podados.
O SQLite armazena os trials anteriores. A retomada não garante a mesma
sequência futura de propostas que uma execução ininterrupta do TPE.
Mudar o nome de estudo, a configuração compatível com os dados, o objetivo,
a semente ou as origens cria outro identificador. Use um novo nome para
outro experimento após abrir o teste e considere-o exploratório. Os arquivos
de cada modo ficam em `data/processed/optimization/<modo>` e `reports/<modo>`.
Os arquivos de mesmo nome nas pastas principais correspondem à última etapa
que os produziu. O comando `studies` atualiza o catálogo dos estudos.

O cache de origens usa NPY mapeado em disco para máscaras, aprovação e
componentes float32. Acertos e diagnósticos ficam em arquivos separados.
A chave inclui dados anteriores, corte, candidatos, parâmetros e versão.
O limite `cache.max_mib` protege contra um intervalo maior que o orçamento.
A limpeza entre execuções remove entradas antigas acima do limite. FULL usa
todos os concursos elegíveis e todas as combinações, e requer orçamento
adequado de disco ou intervalos menores. Consulte o benchmark antes de usar
esse modo. A projeção cobre ajuste, extração, comparações e trials sobre
seis pesos, sem todas as variações opcionais, relatórios e custos de I/O.
