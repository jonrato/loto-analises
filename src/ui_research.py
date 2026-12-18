from copy import deepcopy
from pathlib import Path
import json
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import re
import shutil

import pandas as pd
import streamlit as st
import yaml

from . import tasks
from .backtesting import split,interval
from .combinations import UNIVERSE
from .data_updater import PORTAL,check_latest,update,restore_backup
from .runtime import cloud_mode, history_path, session_root, ROOT
from .prediction_registry import serialize
from .ui import OUT,MODES,metrics,show_run,download,table,universe,history_data,read_report
from .validator import validate_draws


def task_controls():
    folders = tasks.jobs()
    if not folders:
        return
    st.subheader("Tarefas locais")
    folder = st.selectbox("Execução",folders,format_func=lambda p:p.name[:12])
    info = tasks.status(folder)
    st.caption(f"{info['state']} · {info['time']}")
    log = folder/"log.txt"
    if log.exists():
        text = log.read_text(errors="replace")[-6000:]
        steps = re.findall(r"Trial (\d+)/(\d+)",text)
        if steps:
            a,b = map(int,steps[-1])
            st.progress(min(1.,a/b),text=f"Trial {a} de {b}")
        st.code(text or "Preparando execução…")
    if st.button("Atualizar andamento"):
        st.rerun()
    if info["state"] in tasks.ACTIVE and st.button("Cancelar tarefa"):
        tasks.cancel(folder)
        st.info("Cancelamento solicitado.")
    outputs = sorted((folder/"results").glob("*.csv"))
    if outputs:
        p = st.selectbox("Resultado local",outputs,format_func=lambda p:p.name)
        if p.stat().st_size<12*2**20:
            st.dataframe(table(p.stem,p.parent),hide_index=True)
        st.caption(str(p))
        if st.checkbox("Preparar arquivo de resultados"):
            bundle = BytesIO()
            meta = folder/"manifest.json"
            if not meta.exists():
                st.warning("Esta tarefa antiga não tem manifesto. Consulte os arquivos locais.")
            else:
                with ZipFile(bundle,"w",ZIP_DEFLATED) as z:
                    for source in (p,meta,folder/"input.json"):
                        z.write(source,source.name)
                st.download_button("Baixar resultado",bundle.getvalue(),p.stem+".zip")
        if (folder/"results/best_strategy.yaml").exists():
            st.download_button("Baixar estratégia congelada",(folder/"results/best_strategy.yaml").read_bytes(),"best_strategy.yaml")


def launch_form(config,df,kind):
    if cloud_mode():
        st.info("CLOUD consulta os relatórios já gerados. Novas tarefas, retomadas e o modo FULL exigem LOCAL.")
        return
    from .optimizer import OBJECTIVES
    cfg = deepcopy(config)
    b = cfg["backtesting"]
    opt = kind=="optimize"
    with st.expander("Configurar nova execução"):
        mode = st.selectbox("Modo",list(b["modes"]))
        b["mode"] = mode
        m = b["modes"][mode]
        first,last = split(len(df),b)["validation"]
        st.caption(f"Somente validação • concursos {first+1} a {last}. O teste permanece reservado.")
        low,high = st.slider("Intervalo de validação",first+1,last,(first+1,last))
        b["start"] = None if low==first+1 else low
        b["end"] = None if high==last else high
        b["k"] = st.number_input("Jogos por concurso",1,1000,b["k"])
        b["random_seed"] = st.number_input("Semente",0,2**31-1,b["random_seed"])
        if mode!="FULL":
            m["candidates"] = st.number_input("Tamanho da amostra",b["k"],UNIVERSE,m["candidates"])
            m["draws"] = st.number_input("Últimos concursos do intervalo",1,last-first,m["draws"])
        if opt:
            o = b["optimization"]
            o["study"] = st.text_input("Nome do estudo, igual para retomar","experimento")
            m["trials"] = st.number_input("Total de trials",1,5000,m["trials"])
            o["objective"] = st.selectbox("Objetivo",OBJECTIVES)
            o["optional"] = st.multiselect("Parâmetros adicionais",["windows","regularization","direction",
                "window","normalization","diversification","filters"])
            st.caption("As configurações compatíveis retomam o estudo. O total inclui os trials podados.")
        n = len(interval(len(df),b,"validation"))
        base = table("backtesting_benchmarks")
        count = m["candidates"] or UNIVERSE
        if len(base):
            r = base[base.modo==mode].iloc[0]
            estimate = n*(r.ajuste_s+(r.features_s+r.trial_por_corte_s*(20+(m["trials"] if opt else 0)))*count/r.candidatas)
        else:
            estimate = n*(.15+count/250000)
        if opt and o["optional"]:
            estimate *= m["trials"]
        st.info(f"Estimativa local • {n} cortes, {estimate:.0f} s antes de exportações, até {n*count*34/2**20:.1f} MiB de cache básico.")
        ok = st.checkbox("Confirmo a execução e o uso de recursos locais")
        if st.button("Iniciar tarefa",disabled=not ok):
            if opt and not re.fullmatch(r"[a-zA-Z0-9_-]{1,50}",o["study"]):
                raise ValueError("Nome do estudo inválido")
            tasks.launch(kind,cfg)
            st.rerun()
    task_controls()


def backtesting(cfg,df,catalog,registry):
    mode = st.selectbox("Relatórios",MODES)
    root = OUT/"optimization"/mode
    d = table("backtesting_results",root)
    if len(d):
        phase = st.radio("Fase",list(d.fase.unique()),horizontal=True)
        d = d[d.fase.eq(phase)]
        a,b = int(d.concurso.min()),int(d.concurso.max())
        if a<b:
            a,b = st.slider("Concursos",a,b,(a,b))
        names = st.multiselect("Estratégias",sorted(d.estrategia.unique()),
            default=[n for n in ["random_baseline","original_weights","optimized"] if n in d.estrategia.values])
        metric = st.selectbox("Métrica",["media","melhor","pior","ge11","ge12","ge13","percentil"])
        sub = d[d.estrategia.isin(names)&d.concurso.between(a,b)]
        if len(sub):
            series = sub.pivot_table(index="concurso",columns="estrategia",values=metric)
            st.dataframe(sub.groupby("estrategia")[["media","melhor","ge11","ge12","percentil"]].mean())
            st.line_chart(series.expanding().mean())
            st.caption("Média acumulada por concurso no recorte. ge12 mede pelo menos um jogo com 12 ou mais acertos.")
            st.bar_chart(sub.groupby("estrategia")[[f"n{i}" for i in range(5,16)]].mean().T,stack=False)
            download(sub,"recorte_"+mode,int(sub.corte.max()),"múltiplas")
        st.caption("Relatórios consolidados abaixo abrangem os intervalos completos da execução salva.")
        key = st.selectbox("Análise",["backtesting_statistical_tests","backtesting_ablation_results",
            "backtesting_strategy_summary","backtesting_annual_results","filter_coverage_summary"])
        data = table(key,OUT if key.startswith("filter") else root)
        st.dataframe(data,hide_index=True)
        download(data,key,int(table("backtesting_results",root).corte.max()),"múltiplas")
    st.warning("O histórico já foi explorado. O teste fora da amostra é retrospectivo. Os rankings amostrais não têm MRR exato.")
    launch_form(cfg,df,"backtest")


def saved_optimization(directory, cfg):
    mode = st.selectbox("Estudo salvo",MODES)
    root = directory/mode
    path = root/"best_strategy.yaml"
    trials = table("optimization_trials",root)
    if not path.exists() or trials.empty:
        st.warning("Este estudo não possui relatórios versionados.")
        return
    item = yaml.safe_load(path.read_text())
    cutoff = item["metadata"]["validation_end"]
    st.caption(f"{item['study']} · validação até {cutoff} · objetivo {item['objective']}")
    complete = trials[trials.status=="COMPLETE"].set_index("trial")
    st.write(f"Melhor trial **{item['trial']}** · {len(complete)} completos de {len(trials)}")
    st.json(item["weights"])
    if len(complete):
        st.line_chart(complete[["value"]])
        st.bar_chart(complete[list(cfg["weights"])])
    st.download_button("Exportar configuração",path.read_bytes(),"best_strategy.yaml")
    key = st.selectbox("Resultados",["backtesting_strategy_summary","optimization_trials",
        "optimization_parameter_importance","optimization_weight_sensitivity","optimization_best_parameters"])
    data = table(key,root)
    st.dataframe(data,hide_index=True)
    if key == "backtesting_strategy_summary":
        cutoff = int(table("backtesting_results",root).corte.max())
    download(data,key,cutoff,item["study"])
    st.caption("Resultados retrospectivos. A escolha pelo Optuna não demonstra vantagem preditiva.")


def optimization(cfg,df,catalog,registry):
    directory = OUT/"optimization"
    if cloud_mode() or not (directory/"studies.sqlite3").exists():
        saved_optimization(directory,cfg)
        launch_form(cfg,df,"optimize")
        return
    from .optimizer import list_studies
    studies = list_studies(directory)
    if not studies.empty:
        st.dataframe(studies,hide_index=True)
        name = st.selectbox("Estudo",studies.study)
        import optuna
        study = optuna.load_study(study_name=name,storage="sqlite:///"+str((directory/"studies.sqlite3").resolve()))
        rows = [dict(trial=t.number,objetivo=t.value,status=t.state.name,
                     segundos=t.duration.total_seconds() if t.duration else None,
                     **dict(zip(cfg["weights"],t.user_attrs.get("weights",[])))) for t in study.trials]
        data = pd.DataFrame(rows)
        if len(rows):
            complete = data[data.status=="COMPLETE"]
            st.progress(float(data.status.isin(["COMPLETE","PRUNED","FAIL"]).mean()),text=f"{len(complete)} completos em {len(data)} trials registrados")
            st.dataframe(data,hide_index=True)
            if len(complete):
                st.line_chart(complete.set_index("trial")[["objetivo"]])
                st.bar_chart(complete.set_index("trial")[list(cfg["weights"])])
                st.json(study.best_trial.user_attrs)
                if len(complete)>1:
                    st.caption("Importância descritiva • módulo da correlação de Spearman")
                    st.bar_chart(complete[[*cfg["weights"],"objetivo"]].corr(method="spearman").objetivo.iloc[:-1].abs())
            download(data,"estudo",study.user_attrs["metadata"]["validation_end"],name)
        for mode in MODES:
            record = directory/mode/"best_strategy.yaml"
            if record.exists() and yaml.safe_load(record.read_text())["study"]==name:
                info = table("backtesting_strategy_summary",record.parent)
                st.dataframe(info[info.estrategia.isin(["optimized","random_baseline"])],hide_index=True)
                st.download_button("Exportar configuração",record.read_bytes(),"best_strategy.yaml")
    st.info("A otimização usa a validação. O melhor trial é uma hipótese experimental.")
    launch_form(cfg,df,"optimize")


def history(cfg,df,catalog,registry):
    if cloud_mode():
        st.warning("Os registros desta sessão são temporários. Exporte o JSON e guarde uma cópia fora da nuvem.")
    with st.expander("Importar registros JSON"):
        st.caption("Selecione um histórico exportado ou uma execução registrada com checksum. "
                   "A importação recalcula os acertos. Alvos já conhecidos ficam retrospectivos. "
                   "IDs duplicados cancelam o lote.")
        source = st.file_uploader("Registros experimentais",type="json")
        if st.button("Importar registros",disabled=source is None):
            count = registry.import_json(source.getvalue(),df)
            st.success(f"Registros importados • {count}")
    if st.button("Avaliar pendências da base local"):
        st.info(f"{registry.evaluate(df)} avaliações novas")
    records = registry.records()
    if not records:
        st.info("Nenhuma execução registrada.")
        return
    stats = [dict(alvo=r["target"],media=r["evaluation"]["games"]["media"],
                  referencia=r["evaluation"]["baseline"]["media"]) for r in records if r["status"]=="prospectiva"]
    st.caption("Indicadores globais incluem todos os resultados prospectivos locais, com igual peso por concurso. O horário local não comprova anterioridade de forma independente.")
    if stats:
        s = pd.DataFrame(stats).groupby("alvo").mean()
        metrics([("Concursos",len(s)),("Média",f"{s.media.mean():.3f}"),("Referência",f"{s.referencia.mean():.3f}")])
    else:
        st.info("Ainda não há resultados com anterioridade local elegível.")
    a,b,c = st.columns(3)
    target = a.selectbox("Alvo",["Todos",*sorted({r["target"] for r in records if "target" in r})])
    strategy = b.selectbox("Estratégia",["Todas",*sorted({r["strategy"] for r in records if "strategy" in r})])
    state = c.selectbox("Situação",["Todas",*sorted({r["status"] for r in records})])
    date = st.selectbox("Data de geração (UTC)",["Todas",*sorted({r["generated"][:10] for r in records if "generated" in r})])
    hits = st.selectbox("Acertos em algum jogo",["Todos",*range(5,16)])
    records = [r for r in records if target in ("Todos",r.get("target")) and strategy in ("Todas",r.get("strategy"))
        and state in ("Todas",r["status"]) and date in ("Todas",r.get("generated","")[:10])
        and (hits=="Todos" or hits in r.get("evaluation",{}).get("games",{}).get("hits",[]))]
    if not records:
        st.info("Sem registros nesse recorte.")
        return
    st.download_button("Exportar histórico filtrado",serialize(records),"historico.json","application/json")
    i = st.selectbox("Execução",range(len(records)),format_func=lambda i:records[i]["id"])
    r = records[i]
    st.write(r["status"],r.get("generated",""))
    if "games" in r:
        show_run(r)
    else:
        st.error(r["error"])


def import_session_workbook(current,content,registry):
    # Sempre comparar o prefixo com o XLSX de referência, inclusive no primeiro upload.
    from zipfile import ZipFile
    target = session_root()/"Lotofacil.xlsx"
    with ZipFile(BytesIO(content)) as archive:
        if sum(i.file_size for i in archive.infolist()) > 64*1024**2:
            raise ValueError("Planilha descompactada acima de 64 MiB")
    if not target.exists():
        shutil.copyfile(current,target)
    update(target,content,registry,session_root()/"backups")
    return target


def settings(cfg,df,catalog,registry):
    cloud = cloud_mode()
    path = history_path(cfg)
    backups = (session_root() if cloud else ROOT/"data")/"backups"
    if cloud:
        st.warning("O XLSX e os registros desta sessão são temporários. Baixe as alterações antes de sair. "
                   "O arquivo no GitHub não será alterado.")
    st.link_button("Resultados oficiais da CAIXA",PORTAL)
    if df is not None:
        st.json(validate_draws(df),expanded=False)
        if st.button("Consultar último concurso na CAIXA"):
            st.json(check_latest(df))
    upload = st.file_uploader("Planilha oficial completa",type="xlsx")
    if st.button("Importar XLSX",disabled=not upload):
        if cloud:
            path = import_session_workbook(path,upload.getvalue(),registry)
        else:
            update(path,upload.getvalue(),registry,backups)
        history_data.clear()
        st.success("Planilha validada. Use o botão abaixo para guardar a base atual.")
        st.rerun()
    if path.is_file():
        st.download_button("Baixar XLSX atual",path.read_bytes(),"Lotofacil.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if cloud:
        st.info("Para atualização permanente, valide o XLSX em LOCAL e atualize o repositório privado.")
        return
    if st.button("Baixar planilha da CAIXA e atualizar"):
        st.success(update(path,None,registry))
    if (backups/"updates.jsonl").exists():
        st.code((backups/"updates.jsonl").read_text()[-3000:])
    choices = list(backups.glob("*.xlsx"))
    if choices:
        selected = st.selectbox("Backups",choices,format_func=lambda p:p.name)
        if st.checkbox("Confirmo recuperar o backup sem reduzir uma base válida") and st.button("Recuperar"):
            st.success(restore_backup(path,selected,registry))
    st.subheader("Parâmetros locais")
    st.caption("Aplicados a novas execuções da interface. O config.yaml e os pesos originais são preservados.")
    settings_file = OUT/"ui_settings.json"
    size = st.number_input("Lote do scoring",512,100000,cfg["scoring"]["batch_size"])
    norm = st.selectbox("Normalização",["logistic","percentile","minmax","zscore","robust"],
        index=["logistic","percentile","minmax","zscore","robust"].index(cfg["scoring"]["normalization"]["method"]))
    if st.button("Salvar parâmetros"):
        settings_file.write_text(json.dumps(dict(batch_size=size,method=norm)))
        st.rerun()
    if st.button("Restaurar parâmetros padrão"):
        settings_file.write_text("{}")
        st.rerun()
    cache = ["combinations","scoring_cache","backtest_cache"]
    for key in cache:
        size = sum(f.stat().st_size for f in (OUT/key).glob("*") if f.is_file())
        st.write(f"{key} • {size/2**20:.1f} MiB")
    chosen = st.multiselect("Caches a limpar",cache)
    confirm = st.checkbox("Confirmo remover apenas os caches selecionados")
    if st.button("Limpar caches",disabled=not chosen or not confirm):
        if any(tasks.status(d)["state"] in tasks.ACTIVE for d in tasks.jobs()):
            raise ValueError("Aguarde o término da tarefa ativa")
        universe.clear()
        read_report.clear()
        history_data.clear()
        for key in chosen:
            if key in cache and (OUT/key).is_dir():
                shutil.rmtree(OUT/key)
        st.rerun()
    task_controls()
