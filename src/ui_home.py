"""Página inicial de consultas, sem dependência dos motores de pesquisa."""
import numpy as np
import streamlit as st

from . import home
from .combinations import binary_to_masks
from .statistics import build_binary_matrix, TOTAL_NUMBERS, DRAW_SIZE

WINDOWS = {f"Últimos {n} concursos": n for n in (5, 10, 20, 30, 50, 100, 200, 500)}
TEXT = "home_sequence"
COLORS = ["#ba521c", "#59697f", "#007662"]


@st.cache_data(max_entries=2, show_spinner=False)
def history_arrays(draws):
    matrix = build_binary_matrix(draws)
    return matrix, binary_to_masks(matrix)


cached_comparisons = st.cache_data(max_entries=4, show_spinner=False)(home.comparisons)


def table(frame):
    configs = {c: st.column_config.NumberColumn(format="%.2f")
               for c in frame.select_dtypes("float").columns}
    configs["Dezena"] = st.column_config.NumberColumn(format="%02d")
    configs["Data"] = st.column_config.DateColumn(format="DD/MM/YYYY")
    st.dataframe(frame, hide_index=True, column_config=configs)


def period(draws):
    choice = st.selectbox("Período", [*WINDOWS, "Histórico completo", "Quantidade personalizada"], index=3)
    count = min(WINDOWS.get(choice, len(draws)), len(draws))
    if choice == "Quantidade personalizada":
        count = st.number_input("Quantidade de concursos", 1, len(draws), min(30, len(draws)))
    window = home.recent(draws, count)
    first, last = window.iloc[0], window.iloc[-1]
    unit = "concurso" if count == 1 else "concursos"
    st.write(f"**{count} {unit}** · nº {first.concurso} em {first.data:%d/%m/%Y} "
             f"até nº {last.concurso} em {last.data:%d/%m/%Y}")
    st.caption(f"Referência de 60% · {count*.6:g} aparições por dezena. "
               "Atraso atual e última aparição consideram todo o histórico. Um traço indica dado desconhecido.")
    return window


def bars(frame):
    data = frame[["Dezena", "Frequência (%)", "Diferença", "Aparições"]].copy()
    data["Situação"] = np.select([data["Diferença"] < 0, data["Diferença"] > 0],
                                 ["Abaixo", "Acima"], default="Na média")
    st.vega_lite_chart(data, {
        "width": "container",
        "height": 235,
        "autosize": {"type": "fit", "contains": "padding"},
        "layer": [
            {"mark": "bar", "encoding": {
                "x": {"field": "Dezena", "type": "ordinal", "sort": frame.Dezena.tolist(),
                      "axis": {"labelAngle": 0}},
                "y": {"field": "Frequência (%)", "type": "quantitative", "scale": {"domain": [0, 100]}},
                "color": {"field": "Situação", "type": "nominal", "legend": {"orient": "bottom"},
                          "scale": {"domain": ["Abaixo", "Na média", "Acima"], "range": COLORS}},
                "tooltip": [{"field": "Dezena"}, {"field": "Aparições"},
                            {"field": "Frequência (%)", "type": "quantitative", "format": ".2f"}]}},
            {"mark": {"type": "rule", "strokeDash": [5, 3], "color": "#182f40"},
             "encoding": {"y": {"datum": 60}}},
        ]}, use_container_width=True)


def grid(active, common=(), frequencies=None):
    cells = []
    for i in range(1, 26):
        label = f"{i:02d}"
        style = ""
        if frequencies is not None:
            pct = frequencies[i]
            light = 96 - .73 * pct
            style = f"background:hsl(170,55%,{light}%);color:{'white' if light < 41 else '#062b26'}"
            label += f"<br><small>{pct:.1f}%</small>"
        elif i in common:
            style = "background:#007662;color:white"
        elif i in active:
            style = "background:#d4e4ff;color:#183866"
        cells.append(f'<div class="cell" style="{style}">{label}</div>')
    st.markdown('<div class="ticket" style="max-width:460px;grid-template-columns:repeat(5,minmax(0,1fr))">'
                + "".join(cells) + "</div>", unsafe_allow_html=True)


def show_ranking(freq):
    left, right = st.columns(2)
    n = left.number_input("Quantidade de dezenas", 1, 25, 5)
    order = right.radio("Ordenar por", ["Mais frequentes", "Menos frequentes"], horizontal=True)
    top = home.ranking(freq, n, least=order == "Menos frequentes")
    st.subheader("  ·  ".join(f"{i:02d}" for i in top.Dezena))
    table(top[["Posição", "Dezena", "Aparições", "Frequência (%)", "Ausências", "Diferença", "Atraso atual"]])
    st.caption("Diferença em aparições frente ao esperado. Empates seguem a ordem numérica.")
    bars(top)


def show_frequencies(freq, window):
    data = home.ordered(freq, st.selectbox("Ordem das 25 dezenas", list(home.ORDERS)))
    bars(data)
    table(data)
    first, last = window.concurso.iloc[[0, -1]]
    csv = data.assign(inicio=first, corte=last, concursos=len(window))
    st.download_button("Exportar frequências em CSV", csv.to_csv(index=False).encode("utf-8-sig"),
                       f"frequencias_{first}_{last}.csv", "text/csv")
    st.subheader("Mapa de frequência")
    st.caption("Tons mais escuros indicam maior frequência no período.")
    grid((), frequencies=freq.set_index("Dezena")["Frequência (%)"])


def set_selection(values):
    st.session_state[TEXT] = home.formatted(values)


def select_numbers(latest):
    text = st.text_input("Dezenas da sequência", key=TEXT, placeholder="01 02 04 05 06 08 09 12 14 15 17 18 19 22 25",
                         help="Separe por espaços, vírgulas, ponto e vírgula ou hífen. Pressione Enter para aplicar.")
    try:
        selected = home.parse_sequence(text)
    except ValueError as exc:
        selected = ()
        if text.strip():
            st.error(str(exc))
        else:
            st.info("Digite ou marque de 1 a 25 dezenas para iniciar a análise.")
    with st.container(key="home_board"):
        for row in range(5):
            for i, col in enumerate(st.columns(5, gap="small"), row * 5 + 1):
                col.button(f"{i:02d}", key=f"home_ball_{i}",
                           type="primary" if i in selected else "secondary",
                           on_click=set_selection, args=(sorted(set(selected) ^ {i}),))
    a, b = st.columns(2)
    a.button("Limpar seleção", on_click=set_selection, args=((),))
    b.button("Carregar último concurso", on_click=set_selection, args=(latest,))
    return selected


def individual(freq, selected):
    data = freq[freq.Dezena.isin(selected)]
    a, b, c = st.columns(3)
    a.metric("Dezenas selecionadas", len(selected))
    b.metric("Frequência média", f"{data['Frequência (%)'].mean():.2f}%")
    c.metric("Aparições somadas", int(data.Aparições.sum()))
    high = home.ranking(data, 1).iloc[0]
    low = home.ranking(data, 1, least=True).iloc[0]
    st.write(f"Mais frequente **{int(high.Dezena):02d}** ({int(high.Aparições)}) · "
             f"Menos frequente **{int(low.Dezena):02d}** ({int(low.Aparições)})")
    st.caption("A soma conta cada dezena individualmente. Uma ocorrência integral exige todas no mesmo concurso.")
    table(data)
    bars(data)


def summary(window, hits, m):
    complete = np.flatnonzero(hits == m)
    st.subheader("Coincidências no período")
    a, b, c = st.columns(3)
    a.metric("Concursos", len(hits))
    b.metric("Média observada", f"{hits.mean():.2f}")
    c.metric("Média teórica", f"{DRAW_SIZE*m/TOTAL_NUMBERS:.2f}")
    st.write(f"Mediana **{np.median(hits):g}** · mínimo **{hits.min()}** · máximo **{hits.max()}** "
             f"· desvio padrão populacional **{hits.std():.2f}**")
    if m > DRAW_SIZE:
        st.info("Uma ocorrência integral é impossível com mais de 15 dezenas. As coincidências são parciais.")
    elif len(complete):
        last = window.iloc[complete[-1]]
        label = "ocorrência integral" if len(complete) == 1 else "ocorrências integrais"
        st.success(f"{len(complete)} {label} no período. Última no concurso "
                   f"{last.concurso} ({last.data:%d/%m/%Y}). Concursos desde então • {len(hits)-1-complete[-1]}.")
    else:
        st.info("Nenhuma ocorrência integral neste período. Consulte a aba Ocorrências históricas para a base completa.")
    dist = home.distribution(hits, m)
    st.subheader("Distribuição de coincidências")
    st.caption("O esperado usa a distribuição hipergeométrica para uma seleção fixa e 15 sorteadas entre 25.")
    st.bar_chart(dist.set_index("Coincidências")[["Concursos", "Esperado"]], stack=False)
    table(dist)


def compare(window, matrix, selected, hits):
    st.subheader("Concurso a concurso")
    results = cached_comparisons(window, matrix, selected, hits)
    low, high = max(0, len(selected)-10), min(len(selected), 15)
    if low < high:
        low, high = st.slider("Faixa de coincidências", low, high, (low, high), key=f"hits_{len(selected)}")
    field = st.selectbox("Ordenar concursos por", ["Data", "Coincidências"])
    ascending = st.radio("Ordem", ["Decrescente", "Crescente"], horizontal=True) == "Crescente"
    view = results[results.Coincidências.between(low, high)]
    st.caption(f"{len(view)} de {len(window)} concursos. A faixa afeta somente este gráfico e esta tabela. "
               "O percentual usa o tamanho da sequência como denominador.")
    if view.empty:
        st.info("Nenhum concurso na faixa escolhida.")
        return
    peak = int(view.Coincidências.max())
    chart = view[["Concurso", "Coincidências"]].copy()
    chart["Máximo"] = chart.Coincidências.eq(peak)
    st.vega_lite_chart(chart, {
        "width": "container",
        "height": 230,
        "autosize": {"type": "fit", "contains": "padding"},
        "encoding": {"x": {"field": "Concurso", "type": "quantitative",
                           "scale": {"zero": False}, "axis": {"tickMinStep": 1, "format": "d"}},
                     "y": {"field": "Coincidências", "type": "quantitative", "axis": {"tickMinStep": 1}},
                     "tooltip": [{"field": "Concurso"}, {"field": "Coincidências"}]},
        "layer": [{"mark": {"type": "line", "color": "#267568"}},
                  {"transform": [{"filter": "datum['Máximo']"}],
                   "mark": {"type": "point", "filled": True, "color": "#c64812", "size": 64}}]
    }, use_container_width=True)
    st.caption(f"Em laranja, os máximos da faixa exibida ({peak} coincidências).")
    view = view.sort_values([field, "Concurso"], ascending=ascending)
    table(view.assign(Destaque=np.where(view.Coincidências.eq(peak), "★ Máximo", "")))


def historical(draws, hits, m):
    st.subheader("Histórico completo")
    st.caption(f"Esta consulta usa os {len(draws)} concursos, independentemente do período selecionado.")
    if m > DRAW_SIZE:
        st.info("Mais de 15 dezenas não podem aparecer juntas em um único sorteio. Veja as coincidências parciais no analisador.")
        return
    matches = draws.loc[hits == m, ["concurso", "data"]].copy()
    label = "Combinação exata" if m == DRAW_SIZE else "Todas as dezenas juntas"
    st.metric(label, len(matches))
    if matches.empty:
        st.info("Nenhuma ocorrência integral em todo o histórico disponível.")
    else:
        matches["data"] = matches.data.dt.date
        table(matches.rename(columns={"concurso": "Concurso", "data": "Data"}).iloc[::-1])


def latest_result(selected, latest, number):
    st.subheader(f"Último concurso oficial · {number}")
    common = sorted(set(latest).intersection(selected))
    absent = sorted(set(selected).difference(latest))
    st.write(f"**{len(common)} de {len(selected)}** ({100*len(common)/len(selected):.2f}%) · "
             f"Coincidentes em verde **{home.formatted(common) or 'nenhuma'}**")
    st.write("Dezenas selecionadas ausentes do sorteio", home.formatted(absent) or "nenhuma")
    a, b = st.columns(2)
    with a:
        st.write("Seleção")
        grid(selected, common)
    with b:
        st.write("Resultado oficial")
        grid(latest, common)


def render(draws):
    st.markdown("""<style>
    .st-key-home_board [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:.35rem}
    .st-key-home_board [data-testid="stColumn"]{min-width:0!important;flex:1 1 0!important}
    .st-key-home_board .stButton,.st-key-home_board [data-testid="stElementContainer"]{width:100%!important}
    .st-key-home_board button{padding:.25rem 0!important;width:100%;min-height:44px;touch-action:manipulation}
    .ticket .cell{padding:9px 0;font-size:clamp(.85rem,3vw,1.1rem)}
    @media(max-width:480px){
      .ticket .cell small{font-size:.68rem}
      .st-key-home_board [data-testid="stHorizontalBlock"]{gap:.2rem}
      .st-key-home_board button{min-height:40px;font-size:.9rem}
    }
    </style>""", unsafe_allow_html=True)
    window = period(draws)
    matrix, masks = history_arrays(draws)
    freq = home.frequencies(matrix, len(window))
    ranking, frequency, analyzer, occurrences = st.tabs([
        "Ranking de dezenas", "Frequências", "Analisador de sequência", "Ocorrências históricas"])
    with ranking:
        show_ranking(freq)
    with frequency:
        show_frequencies(freq, window)
    latest = np.flatnonzero(matrix[-1]) + 1
    with analyzer:
        selected = select_numbers(latest)
        if selected:
            all_hits = home.coincidences(masks, selected)
            hits = home.recent(all_hits, len(window))
            st.warning("Uma sequência escolhida após observar os resultados tem desempenho descritivo. "
                       "Essa comparação não demonstra vantagem preditiva.")
            individual(freq, selected)
            summary(window, hits, len(selected))
            compare(window, home.recent(matrix, len(window)), selected, hits)
            latest_result(selected, latest, draws.concurso.iloc[-1])
    with occurrences:
        if selected:
            st.write("Seleção", home.formatted(selected))
            historical(draws, all_hits, len(selected))
        else:
            st.info("Escolha as dezenas na aba Analisador de sequência para consultar o histórico completo.")
