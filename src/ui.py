"""Componentes de apresentação locais."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import json

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from .backtesting import ALGORITHM
from .combinations import UNIVERSE, load_universe,mask_to_combination
from .data_updater import checked,history_lock
from .delays import build_delay_matrix
from .features import GROUPS
from .filters import LIMITS
from .loader import BALL_COLUMNS
from .prediction_registry import serialize
from .predictor import Predictor,games_frame
from .statistics import build_binary_matrix
from .strategies import LABELS
from .runtime import ROOT, PROCESSED, cloud_mode, history_path, project_path, session_root

OUT = PROCESSED
REPORTS = ROOT/"reports"
MODES = ("STANDARD","FAST")


def stamp(path):
    return (path.stat().st_mtime_ns,path.stat().st_size) if path.exists() else (0,0)


@st.cache_data(max_entries=3,show_spinner=False)
def history_data(path,identity,version):
    return checked(path)


@st.cache_data(max_entries=30,show_spinner=False)
def read_report(path,identity,version):
    return pd.read_csv(path)


def table(name,root=OUT):
    path = root/(name+".csv")
    return read_report(path,stamp(path),ALGORITHM) if path.exists() else pd.DataFrame()


@st.cache_resource(max_entries=1,show_spinner=False)
def universe(options,identity,version):
    return load_universe(**options)


def metrics(values):
    width = 2 if len(values) > 3 else len(values)
    cols = st.columns(width)
    for i,(label,value) in enumerate(values):
        cols[i % width].metric(label,value)


def board(numbers):
    active = set(numbers)
    cells = "".join(f'<div class="cell {"picked" if i in active else ""}">{i:02}</div>'
                    for i in range(1,26))
    st.markdown('<div class="ticket">'+cells+'</div>',unsafe_allow_html=True)


def download(df,name,cutoff,strategy="análise",version=ALGORITHM):
    copy = df.copy()
    if "corte" not in copy:
        copy["corte"] = cutoff
    if "estrategia" not in copy:
        copy["estrategia"] = strategy
    copy["versao"] = version
    st.download_button("Exportar CSV",copy.to_csv(index=False).encode("utf-8-sig"),
                       name+".csv","text/csv",key="download_"+name)


def show_run(r):
    st.caption(f"{r['strategy']} · corte {r['cutoff']} · alvo {r['target']} · "
               f"{r['ranking']} · {r['approved']:,} candidatas · {r['seconds']:.2f} s")
    if len(r["games"])>1:
        j = st.selectbox("Jogo",range(len(r["games"])),format_func=lambda i:f"Jogo {i+1}",
                         key="game"+r["id"])
    else:
        j = 0
    game = r["games"][j]
    a,b = st.columns([1,2])
    with a:
        board(game["numbers"])
        st.caption(" · ".join(f"{i:02}" for i in game["numbers"]))
    with b:
        metrics([("Índice experimental",f"{game['score']:.6f}"),("Posição",game["position"])])
        st.dataframe(pd.DataFrame({"peso":game["weights"],"contribuição":game["contributions"]}))
        st.caption("O índice ordena combinações. Não representa probabilidade de acerto.")
    with st.expander("Estrutura e valores das features"):
        st.json(dict(estrutura=game["structure"],features=game["raw"]))
    ev = r.get("evaluation")
    if ev:
        st.write("Resultado importado",mask_to_combination(ev["official"]).tolist())
        st.json(ev)
    rows = games_frame(r)
    st.dataframe(rows,hide_index=True)
    download(rows,"jogos_"+r["id"],r["cutoff"],r["strategy"],r["version"])
    st.download_button("Configuração e explicações em JSON",serialize(r),r["id"]+".json","application/json")


def dashboard(cfg,df,catalog,registry):
    x = build_binary_matrix(df)
    records = registry.records()
    last = df.iloc[-1]
    metrics([("Concursos",len(df)),("Último concurso",int(last.concurso)),
             ("Data do sorteio",last.data.strftime("%d/%m/%Y")),("Universo","3.268.760")])
    a,b = st.columns([1,2])
    with a:
        st.subheader("Último resultado")
        board(last[BALL_COLUMNS])
        log = (session_root() if cloud_mode() else ROOT/"data")/"backups/updates.jsonl"
        update = json.loads(log.read_text().splitlines()[-1])["data"] if log.exists() else "Sem registro local"
        st.caption(f"Última atualização • {update}")
        st.caption(f"{len(np.unique(x,axis=0))} combinações distintas")
    with b:
        st.subheader("Frequência por dezena")
        w = st.selectbox("Últimos concursos",cfg["analysis"]["frequency_windows"],index=2)
        values = pd.DataFrame(dict(Histórico=x.mean(0),Recente=x[-w:].mean(0)),index=np.arange(1,26))
        st.bar_chart(values,stack=False,color=["#067355","#E4A13E"])
        with st.expander("Frequências e atrasos atuais"):
            st.dataframe(values.assign(atraso=build_delay_matrix(x)[-1]))
    metrics([("Pendentes",sum(r["status"]=="pendente" for r in records)),
             ("Prospectivas locais",sum(r["status"]=="prospectiva" for r in records)),
             ("Cache do universo","Presente" if (OUT/"combinations/all_combinations.npy").exists() else "Ausente")])
    st.info("Referência padrão • seleção uniforme. Não há vantagem preditiva demonstrada nos estudos retrospectivos originais.")
    summary = table("backtesting_strategy_summary",OUT/"optimization/STANDARD")
    if len(summary):
        st.subheader("Teste retrospectivo · STANDARD")
        st.dataframe(summary[summary.fase.eq("test") & summary.estrategia.isin(
            ["random_baseline","original_weights","optimized"])][["estrategia","media","melhor","ge12","concursos"]],hide_index=True)
    st.caption("ge12 é a fração de carteiras com ao menos um jogo de 12 ou mais acertos.")


def analyses(cfg,df,catalog,registry):
    numbers = st.multiselect("Dezenas",range(1,26),default=[1,5,10,20,25])
    w = st.selectbox("Janela histórica",[*cfg["analysis"]["frequency_windows"],len(df)])
    window = build_binary_matrix(df.tail(w))
    v = pd.DataFrame({"dezena":range(1,26),"frequência":window.mean(0),
                      "atraso na janela":build_delay_matrix(window)[-1]})
    st.dataframe(v[v.dezena.isin(numbers)],hide_index=True)
    st.caption("−1 indica atraso desconhecido. Os relatórios salvos abaixo usam o corte da última análise.")
    files = {"Frequências":("annual_heatmap",["frequency_historical","binomial_tests","annual_frequency"]),
        "Aleatoriedade":("autocorrelation",["uniformity_tests","runs_test","permutation_persistence"]),
        "Atrasos":("delay_hazard",["delay_statistical_tests","delay_statistics","delay_model_comparison"]),
        "Repetições":("repetition_distribution",["repetition_distribution","repetition_statistical_tests"]),
        "Correlações":("pair_adjusted_lift_heatmap",["correlation_statistical_tests","pair_correlations","trio_correlations"]),
        "Estrutura":("sum_distribution",["structural_statistical_tests","structural_feature_summary"])}
    draws = table("draws")
    cutoff = len(draws) if len(draws) else "desconhecido"
    index = OUT/"report_cuts.json"
    cuts = json.loads(index.read_text()) if index.exists() else {}
    if cutoff!=len(df):
        st.warning("Os arquivos de análise podem estar desatualizados. Reexecute o bloco correspondente.")
    st.info("Frequências descrevem a amostra. Significância após correção não demonstra capacidade preditiva.")
    if cloud_mode():
        topic = st.selectbox("Tema estatístico", list(files))
        files = {topic: files[topic]}
    for tab,(label,(picture,options)) in zip(st.tabs(list(files)),files.items()):
        with tab:
            name = st.selectbox("Relatório",options,key=label)
            file = REPORTS/(picture+".png")
            if file.exists():
                st.image(str(file))
            t = table(name)
            if "dezena" in t:
                t = t[t.dezena.isin([0,*numbers])]
            if "a" in t:
                t = t[t[[k for k in ("a","b","c") if k in t]].isin(numbers).any(axis=1)]
            st.dataframe(t,hide_index=True)
            info = cuts.get(name+".csv",{})
            end = info.get("corte",cutoff)
            if end!=len(df):
                st.warning(f"Relatório salvo com corte em {end}.")
            download(t,name,end,version=info.get("versao",ALGORITHM))


def weight_editor(default,key):
    keys = [key+g for g in GROUPS]
    def reset(values):
        for k,v in zip(keys,values):
            st.session_state[k] = float(v)
    def normalize():
        values = np.array([st.session_state[k] for k in keys],float)
        if values.sum()>0:
            reset(values*100/values.sum())
    for k,g in zip(keys,GROUPS):
        st.session_state.setdefault(k,100.*default[g])
    for group in range(2):
        for j,col in enumerate(st.columns(3)):
            i = group*3+j
            col.number_input(LABELS[i]+" (%)",0.,100.,step=.1,key=keys[i])
    a,b = st.columns(2)
    a.button("Normalizar para 100%",on_click=normalize,key=key+"norm")
    b.button("Restaurar pesos originais",on_click=reset,args=([15.,25.,20.,20.,10.,10.],),key=key+"reset")
    vals = [st.session_state[k]/100 for k in keys]
    st.caption(f"Soma • {100*sum(vals):.4f}%")
    if not np.isclose(sum(vals),1,atol=1e-10,rtol=0):
        st.warning("Ajuste a soma dos pesos para 100%.")
    return dict(zip(GROUPS,vals))


def generator(cfg,df,catalog,registry):
    cloud = cloud_mode()
    names = catalog.names()
    if cloud:
        st.info("CLOUD permite geração uniforme e filtrada com até 10 mil candidatas e 50 jogos. "
                "Use LOCAL para ranking ponderado e universo completo.")
        names = ["random_baseline","filtered_random"]
    name = st.selectbox("Estratégia",names)
    resolved = catalog.resolve(name)
    local = catalog.describe(name)
    st.caption(local["descricao"])
    a,b,c = st.columns(3)
    k = a.number_input("Quantidade",1,50 if cloud else 1000,10)
    seed = b.number_input("Semente",0,2**31-1,42)
    default = resolved["backtesting"]
    size = c.number_input("Janela de ajuste",2,len(df),
        min(len(df),default["rolling_size"]) if default["window"]=="rolling" else len(df))
    sample = None
    if cloud:
        sample = st.number_input("Candidatas",k,10000,1000)
    elif st.radio("Universo",["Amostra","Completo"],horizontal=True)=="Amostra":
        sample = st.number_input("Candidatas",k,UNIVERSE,10000)
    custom = None
    if set(local["pesos"])==set(GROUPS):
        if st.checkbox("Personalizar pesos"):
            custom = weight_editor(local["pesos"],"gen"+name)
        else:
            st.json(local["pesos"],expanded=False)
    filters = deepcopy(resolved["filters"])
    div = deepcopy(resolved["scoring"]["diversification"])
    if name!="random_baseline":
        with st.expander("Filtros e diversidade"):
            filters["exclude_previous_draws"] = st.checkbox("Excluir resultados anteriores",filters["exclude_previous_draws"],key="hist"+name)
            for field,title in [("include_numbers","Exigir dezenas"),("exclude_numbers","Excluir dezenas")]:
                filters[field] = st.multiselect(title,range(1,26),default=filters[field],key=field+name)
            active = st.multiselect("Limites estruturais",list(LIMITS),
                default=[g for g,r in filters["limits"].items() if r["enabled"]],key="act"+name)
            for g,(lo,hi) in LIMITS.items():
                r = filters["limits"][g]
                r["enabled"] = g in active
                if r["enabled"]:
                    adaptive = st.checkbox(g+" • quantis históricos",value=r["mode"]=="adaptive",key=name+g+"ad")
                    if adaptive:
                        r["mode"]="adaptive"
                        r["lower"],r["upper"] = st.slider(g,0.,1.,(.05,.95),key=name+g+"q")
                    else:
                        r["mode"]="fixed"
                        r["min"],r["max"] = st.slider(g,lo,hi,(r["min"] if r.get("min") is not None else lo,
                            r["max"] if r.get("max") is not None else hi),key=name+g+"l")
            div["enabled"] = st.checkbox("Diversificar",div["enabled"],key="div"+name)
            if div["enabled"]:
                div["max_shared"] = st.slider("Máximo em comum",5,15,div["max_shared"])
                div["min_hamming"] = st.slider("Hamming mínimo",0,20,div["min_hamming"])
                div["penalty"] = st.slider("Penalidade",0.,1.,float(div["penalty"]))
                div["min_diversity"] = st.slider("Diversidade mínima",0.,1.,float(div["min_diversity"]))
    if st.button("Gerar combinações",type="primary"):
        with st.spinner("Calculando a carteira e a referência uniforme…"):
            cache = dict(cfg["combinations"]["cache"])
            cache["directory"] = str(project_path(cache["directory"]))
            path = Path(cache["directory"])/"all_combinations.npy"
            u = None if cloud else universe(cache,stamp(path),ALGORITHM)
            st.session_state.run = Predictor(cfg,df,u,OUT).generate(name,k,seed,sample,size,custom,filters,div,direct=cloud)
    if "run" in st.session_state:
        r = st.session_state.run
        st.subheader("Última geração")
        show_run(r)
        if st.button("Registrar esta execução e a referência",disabled="registered" in r):
            path = history_path(cfg)
            with history_lock(session_root()/"register" if cloud else path):
                registry.register(r,checked(path))
            st.session_state.run = next(v for v in registry.records() if v["id"]==r["id"])
            st.success("Carteiras registradas no SQLite.")


def strategies(cfg,df,catalog,registry):
    name = st.selectbox("Estratégia",catalog.names())
    info = catalog.describe(name)
    st.write(info["descricao"])
    st.caption(info["origem"]+" • "+info["evidencia"])
    comparison = st.multiselect("Comparar pesos",catalog.names(),default=["original_weights","equal_weights","conservative"])
    if comparison:
        st.bar_chart(pd.DataFrame({n:catalog.describe(n)["pesos"] for n in comparison}).fillna(0),stack=False)
    st.json(info,expanded=False)
    evidence = catalog.evidence(name)
    if len(evidence):
        st.caption("Comparações retrospectivas. A data indica a última gravação do relatório.")
        st.dataframe(evidence,hide_index=True)
    else:
        st.info("Não há avaliação associada a essa configuração.")
    if cloud_mode():
        st.info("Catálogo CLOUD disponível para consulta. Crie e importe estratégias no modo LOCAL.")
        if name in catalog.items:
            st.download_button("Baixar estratégia", catalog.items[name].read_bytes(), name+".yaml")
        return
    st.subheader("Adicionar ao catálogo")
    label = st.text_input("Identificador novo")
    file = st.file_uploader("Importar estratégia YAML",type=["yaml","yml"])
    values = None if file else weight_editor(cfg["weights"],"custom")
    if st.button("Salvar estratégia"):
        catalog.save(label,yaml.safe_load(file.getvalue()) if file else {"weights":values})
        st.rerun()
