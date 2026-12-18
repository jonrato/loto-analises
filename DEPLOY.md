# Deploy no Streamlit Community Cloud

A aplicação fica acessível pelo navegador do celular e do computador, sem VPN, Tailscale, VPS, Docker ou domínio próprio. O plano gratuito do Streamlit Community Cloud republica a partir do repositório GitHub.

Arquivo de entrada: `app.py`  
Python: **3.12** (selecione nas configurações avançadas; é o padrão atual da plataforma)

## 1. Inicializar Git neste projeto

Execute na raiz `lotofacil-analysis`. Não use o Git da pasta pessoal.

```sh
cd /Users/jeff/Documents/lotofacil-analysis
git init
git branch -M main
git add -A
git status
git commit -m "$(cat <<'EOF'
Prepare the Streamlit Community Cloud deployment with LOCAL and CLOUD modes.

EOF
)"
```

## 2. Enviar a um repositório GitHub privado

Crie o repositório **privado** vazio (sem README automático, se ainda não existir) e associe o remoto. O nome remoto pode ser `loto-analises`; o código local continua em `lotofacil-analysis`.

```sh
git remote add origin https://github.com/jonrato/loto-analises.git
git push -u origin main
```

Se o GitHub já tiver um commit inicial só com README:

```sh
git pull origin main --allow-unrelated-histories --no-edit
git push -u origin main
```

Em **GitHub → Settings → General → Danger zone**, confirme que o repositório é **Private**.  
Em **Settings → Collaborators**, conceda acesso à conta usada no Streamlit Cloud.

Não commite `.env`, `.streamlit/secrets.toml`, `.venv/`, SQLite, caches nem backups.

## 3. Configuração no GitHub

- Mantenha o repositório privado.
- Autorize o Streamlit Community Cloud a ler o repositório (OAuth GitHub na primeira conexão).
- O histórico oficial versionado está em `data/raw/Lotofacil.xlsx`.
- Relatórios compactos, `config.yaml`, estratégias e testes devem permanecer no `main`.

## 4. Deploy no Streamlit Community Cloud

1. Acesse [share.streamlit.io](https://share.streamlit.io) e entre com GitHub.
2. **Create app** → **From existing repo**.
3. Repository: `jonrato/loto-analises`.
4. Branch: `main`.
5. Main file path: `app.py`.
6. **Advanced settings**:
   - Python version: `3.12`
   - Secrets:

```toml
LOTOFACIL_MODE = "CLOUD"
```

7. Deploy. A URL pública segue o padrão `https://<nome-do-app>.streamlit.app`.

A plataforma instala `requirements.txt`. Não é necessário `packages.txt` neste projeto.

## 5. Ambiente CLOUD

| Origem | Efeito |
|---|---|
| Variável `LOTOFACIL_MODE=CLOUD` | Ativa o modo nuvem |
| Secrets do Streamlit (`LOTOFACIL_MODE = "CLOUD"`) | Mesmo efeito; chaves de primeiro nível também viram variáveis de ambiente |
| Ausência de configuração | **LOCAL** |

No CLOUD a Home, as frequências, o ranking, o analisador de sequências, as visualizações estatísticas e a consulta aos relatórios de backtesting e otimização já versionados permanecem disponíveis. O universo completo não é gerado na inicialização. Backtesting e Optuna FULL ficam desabilitados. O gerador usa no máximo 10 mil candidatas e 50 jogos.

Para simular localmente:

```sh
LOTOFACIL_MODE=CLOUD .venv/bin/streamlit run app.py
```

## 6. Atualizar a aplicação

Altere o código, valide com os testes e envie ao `main`:

```sh
.venv/bin/python -m pytest -q
git add -A
git commit -m "Describe the reason for the change."
git push origin main
```

O Streamlit Cloud detecta o push e faz o redeploy. Em **Manage app → Reboot** force uma nova subida se o cache da plataforma estiver desatualizado.

## 7. Atualizar o histórico oficial

O disco da aplicação na nuvem **não é persistente**. Uploads feitos só na interface CLOUD podem desaparecer após reboot, inatividade ou novo deploy.

1. Em LOCAL, importe a planilha completa da CAIXA (aba `LOTOFÁCIL`) em **Dados e configurações** ou:

```sh
.venv/bin/python main.py --block update --xlsx caminho/Lotofacil.xlsx
.venv/bin/python main.py --block validate
```

2. Confirme `data/raw/Lotofacil.xlsx` no repositório.
3. Faça commit e `git push origin main`.
4. Aguarde o redeploy.

Na nuvem você pode importar um XLSX temporário pela interface e baixá-lo de volta. Para tornar a base permanente, versionar o arquivo no GitHub.

Registros experimentais: exporte JSON em **Histórico experimental** e importe na sessão seguinte. Não há PostgreSQL nem Supabase neste estágio.

## 8. Limitações

- Recursos gratuitos: memória e CPU limitados; não execute FULL, Optuna longo nem geração do universo de 3.268.760 combinações.
- Armazenamento efêmero: SQLite, uploads e caches da sessão podem ser apagados.
- O XLSX do repositório é a base inicial compartilhada.
- Consultas à API da CAIXA dependem da rede e podem falhar; prefira o XLSX.
- A URL `*.streamlit.app` é pública para quem a conhecer. O código permanece no GitHub privado; não coloque senhas no repositório.
- Índices da interface são experimentais e não demonstram vantagem preditiva.
