# Motor de combinações e filtros

O universo tem 3268760 máscaras uint32 (12.469 MiB de dados). A enumeração combina metades de 12 e 13 bits, ordena o resultado e processa lotes de 100000. O bit zero representa 01. SHA-256, formato, cardinalidade e ordem estrita validam o NPY antes da reutilização. O mapeamento de leitura evita copiar o arquivo.

O histórico contém 3857 concursos, 3857 combinações distintas e 0 repetições. O pico residente do processo até a medição foi 277.0 MiB.

## Impacto dos filtros

Cada regra devolve uma máscara de aprovação. Limites fixos são inclusivos. Em modo adaptativo usamos quantis lineares com piso inferior e teto superior, por posição nas linhas e colunas. A janela usa os últimos concursos disponíveis e repetições internas a essa janela. Limites e motivos de rejeição ficam nos CSVs.

| Regra | Entrada | Remoções | Remoções isoladas | Restantes | Tempo (s) |
|---|---:|---:|---:|---:|---:|
| exclude_previous_draws | 3268760 | 3857 | 3857 | 3264903 | 0.06341 |

Restaram 3264903 candidatos. A remoção acumulada foi 0.117996%.

## Cobertura preliminar

Para cada alvo usamos apenas concursos anteriores. A fração preservada é a média das frações em cada data. Para regras adicionais reutilizamos a mesma amostra uniforme com semente fixa, sujeita a erro amostral correlacionado entre datas.

- exclude_previous_draws aprovou 3857/3857 (100.000000%). Fração preservada 99.941017% (exato), diferença +0.058983 p.p.

- conjunto aprovou 3857/3857 (100.000000%). Fração preservada 99.941017% (exato), diferença +0.058983 p.p.

## Desempenho

Tempos locais de uma execução. A geração exclui escrita em disco. O cache inclui verificação e pode estar aquecido. A memória é o máximo residente acumulado do processo. O ensaio estrutural usa todo o suporte físico e não restringe a seleção real.

- geração em 0.06178 s, pico de 188.9 MiB.
- cache validado em 0.00898 s, pico de 201.4 MiB.
- conversão ida e volta em 0.11330 s, pico de 201.4 MiB.
- contagem de bits em 0.00041 s, pico de 201.4 MiB.
- exclusão histórica em 0.07159 s, pico de 201.4 MiB.
- 13 limites estruturais em 1.13245 s, pico de 277.0 MiB.
- validação em lotes em 0.00174 s, pico de 277.0 MiB.

## Limitações e reprodução

A exclusão histórica é experimental. Sob independência uniforme, cada combinação já sorteada mantém a mesma chance individual de qualquer outra. Cobertura histórica não demonstra ganho preditivo. Regras redundantes podem remover zero após etapas anteriores. O ajuste temporal precisa ser refeito em cada corte. Nenhum score é atribuído pelo motor.

```sh
.venv/bin/python main.py --block 7
.venv/bin/python main.py --block universe
.venv/bin/python main.py --block filters
.venv/bin/python main.py --block coverage
.venv/bin/python main.py --block benchmarks
```
