"""Análisis exploratorio: red global de exportaciones y episodios de desacople y reacople, 2000-2023."""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import asistente as asi

st.set_page_config(page_title="Red global: desacople y reacople", layout="wide")

RAIZ = Path(__file__).parent
REQUERIDOS = ["aristas.parquet", "nodos.parquet", "red_anual.parquet", "episodios.parquet",
              "benchmarks.csv", "politica_colombia_anual.parquet"]


def ubicar_datos():
    """Busca la carpeta con los datos: junto a app.py, en datos/ o data/, o en cualquier subcarpeta."""
    for c in [RAIZ, RAIZ / "datos", RAIZ / "data"]:
        if (c / "aristas.parquet").exists():
            return c
    hallado = next(RAIZ.rglob("aristas.parquet"), None)
    return hallado.parent if hallado else None


DATOS = ubicar_datos()
faltan = [f for f in REQUERIDOS if DATOS is None or not (DATOS / f).exists()]
if faltan:
    st.error("Faltan archivos de datos en el repositorio: " + ", ".join(faltan))
    visibles = sorted(str(p.relative_to(RAIZ)) for p in RAIZ.rglob("*")
                      if p.is_file() and ".git" not in p.parts)
    st.write("Archivos que la app encuentra en el repositorio:", visibles)
    st.info("Suba los archivos faltantes a la misma carpeta de app.py (git add *.parquet *.csv, "
            "git commit, git push) y reinicie la app desde Manage app.")
    st.stop()


@st.cache_data
def cargar():
    a = pd.read_parquet(DATOS / "aristas.parquet")
    n = pd.read_parquet(DATOS / "nodos.parquet")
    r = pd.read_parquet(DATOS / "red_anual.parquet")
    ep = pd.read_parquet(DATOS / "episodios.parquet")
    b = pd.read_csv(DATOS / "benchmarks.csv")
    pol = pd.read_parquet(DATOS / "politica_colombia_anual.parquet")
    nombres = n.drop_duplicates("iso3").set_index("iso3").nombre.fillna(n.iso3).to_dict()
    return a, n, r, ep, b, pol, nombres


a, n, r, ep, bench, pol, nombres = cargar()
paises = sorted(nombres, key=lambda c: nombres[c])
etq = lambda c: f"{c} · {nombres.get(c, c)}"
idx = lambda c: paises.index(c) if c in paises else 0

st.title("Red global de exportaciones: desacople y reacople, 2000–2023")
st.caption("Fuente: FMI, exportaciones bilaterales FOB. Intensidad = x·W / (Xᵢ·Mⱼ). "
           "Episodios detectados con las reglas de construir_red.py (ver LEEME.md).")

# ------------------------------------------------------------------ barra lateral: Groq
with st.sidebar:
    st.header("Asistente IA (Groq)")
    clave = st.text_input("API key de Groq", type="password", key="groq_key",
                          help="Se guarda solo en esta sesión del navegador; la app la descarta al cerrar.")
    if not clave:
        try:
            clave = st.secrets.get("GROQ_API_KEY", "")
        except Exception:  # sin archivo de secretos
            clave = ""
    modelo = None
    if clave:
        if st.session_state.get("_clave_validada") != clave:
            try:
                st.session_state["_modelos"] = asi.modelos_disponibles(asi.cliente(clave))
                st.session_state["_clave_validada"] = clave
            except Exception as err:  # clave inválida o servicio caído
                st.session_state.pop("_clave_validada", None)
                st.error(f"Groq rechazó la conexión: {err}")
        if st.session_state.get("_clave_validada") == clave:
            modelo = st.selectbox("Modelo", st.session_state["_modelos"])
            st.caption("Conectado. Use la pestaña Asistente IA.")
    else:
        st.caption("Ingrese su clave para activar el asistente (console.groq.com › API Keys).")

tabs = st.tabs(["Red global", "País", "Díada", "Episodios", "Casos de referencia", "Asistente IA"])

# ------------------------------------------------------------------ Red global
with tabs[0]:
    c1, c2 = st.columns(2)
    var = c1.selectbox("Métrica", ["modularidad", "jaccard_backbone", "comunidades",
                                   "aristas_backbone", "densidad", "comercio_total_usd"])
    c1.plotly_chart(px.line(r, x="t", y=var, markers=True), width="stretch")
    cuenta = ep[ep.relevante].groupby(["inicio", "tipo"]).size().reset_index(name="episodios")
    c2.markdown("**Episodios relevantes por año de inicio**")
    c2.plotly_chart(px.bar(cuenta, x="inicio", y="episodios", color="tipo"), width="stretch")

    st.markdown("**Comunidades del backbone**")
    anio = st.slider("Año", int(n.t.min()), int(n.t.max()), int(n.t.max()), key="anio_com")
    nc = n[n.t == anio].copy()
    nc["comunidad"] = nc.comunidad.astype(str)
    st.plotly_chart(px.choropleth(nc, locations="iso3", color="comunidad", hover_name="nombre",
                                  hover_data=["pagerank", "estab_comunidad"]), width="stretch")

# ------------------------------------------------------------------ País
with tabs[1]:
    c1, c2 = st.columns([1, 3])
    pais = c1.selectbox("País", paises, index=idx("COL"), format_func=etq)
    met = c1.multiselect("Métricas", ["pagerank", "betweenness", "restriccion", "hhi_exp",
                                      "estab_comunidad"], default=["pagerank", "hhi_exp"])
    np_ = n[n.iso3 == pais]
    if met:
        c2.plotly_chart(px.line(np_.melt("t", met), x="t", y="value", facet_row="variable",
                                markers=True, height=180 * len(met))
                        .update_yaxes(matches=None, title=None), width="stretch")

    anio_p = st.slider("Año", int(a.t.min()), int(a.t.max()), int(a.t.max()), key="anio_p")
    k = st.slider("Socios en la red ego", 5, 30, 12)
    c3, c4 = st.columns(2)
    sal = a[(a.t == anio_p) & (a.i == pais)].nlargest(k, "x_usd")
    ent = a[(a.t == anio_p) & (a.j == pais)].nlargest(k, "x_usd")
    c3.markdown("**Principales destinos (participación en sus exportaciones)**")
    c3.plotly_chart(px.bar(sal.sort_values("sh_exp_i"), x="sh_exp_i", y="j", orientation="h"),
                    width="stretch")
    c4.markdown("**Red ego: socios principales y vínculos entre ellos**")
    socios = set(sal.j) | set(ent.i) | {pais}
    sub = a[(a.t == anio_p) & a.i.isin(socios) & a.j.isin(socios) & a.backbone]
    G = nx.Graph()
    G.add_nodes_from(socios)
    G.add_weighted_edges_from(sub[["i", "j", "x_usd"]].itertuples(index=False, name=None))
    pos = nx.spring_layout(G, weight=None, seed=1)
    ex, ey = [], []
    for u, v in G.edges:
        ex += [pos[u][0], pos[v][0], None]; ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure([go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.6, color="#bbb"),
                                hoverinfo="skip"),
                     go.Scatter(x=[pos[v][0] for v in G], y=[pos[v][1] for v in G], mode="markers+text",
                                text=list(G), textposition="top center", hovertext=[nombres.get(v, v) for v in G],
                                marker=dict(size=[18 if v == pais else 10 for v in G],
                                            color=["#d62728" if v == pais else "#1f77b4" for v in G]))])
    fig.update_layout(showlegend=False, xaxis_visible=False, yaxis_visible=False, height=450)
    c4.plotly_chart(fig, width="stretch")

    st.markdown("**Episodios en los que participa**")
    st.dataframe(ep[(ep.i == pais) | (ep.j == pais)].sort_values(["inicio", "base_usd"], ascending=[True, False])
                 [["i", "j", "tipo", "inicio", "base_usd", "caida_max_pct", "reacople", "estado",
                   "relevante", "posibles_conductos"]], width="stretch", hide_index=True)

# ------------------------------------------------------------------ Díada
with tabs[2]:
    c1, c2, c3 = st.columns(3)
    i = c1.selectbox("Exportador (i)", paises, index=idx("COL"), format_func=etq, key="di")
    j = c2.selectbox("Importador (j)", paises, index=idx("VEN"), format_func=etq, key="dj")
    serie = c3.radio("Serie", ["log_int", "x_usd", "sh_exp_i", "sh_imp_j"], horizontal=True)
    d = a[((a.i == i) & (a.j == j)) | ((a.i == j) & (a.j == i))].copy()
    d["direccion"] = d.i + "→" + d.j
    fig = px.line(d, x="t", y=serie, color="direccion", markers=True)
    for e_ in ep[(ep.i == i) & (ep.j == j)].itertuples():
        color = "#d62728" if e_.tipo == "ruptura" else "#ff7f0e"
        fig.add_vline(x=e_.inicio, line_dash="dash", line_color=color,
                      annotation_text=f"{e_.tipo} {e_.inicio}")
        if not pd.isna(e_.reacople):
            fig.add_vline(x=e_.reacople, line_dash="dot", line_color="#2ca02c",
                          annotation_text=f"reacople {int(e_.reacople)}")
    st.plotly_chart(fig, width="stretch")

    if "COL" in (i, j):
        socio = j if i == "COL" else i
        pc = pol[pol.j == socio]
        if len(pc):
            st.markdown(f"**Capa política GDELT: Colombia–{socio}**")
            vp = st.radio("Indicador", ["prop_conflicto", "goldstein_medio", "prominencia_x1000", "eventos"],
                          horizontal=True)
            st.plotly_chart(px.line(pc, x="t", y=vp, markers=True), width="stretch")

    st.dataframe(ep[((ep.i == i) & (ep.j == j)) | ((ep.i == j) & (ep.j == i))], width="stretch",
                 hide_index=True)

# ------------------------------------------------------------------ Episodios
with tabs[3]:
    c1, c2, c3, c4 = st.columns(4)
    tipos = c1.multiselect("Tipo", ["ruptura", "erosion"], default=["ruptura", "erosion"])
    rango = c2.slider("Año de inicio", int(ep.inicio.min()), int(ep.inicio.max()),
                      (int(ep.inicio.min()), int(ep.inicio.max())))
    solo_rel = c3.checkbox("Solo relevantes", True)
    estados = c4.multiselect("Estado", sorted(ep.estado.unique()), default=sorted(ep.estado.unique()))
    c5, c6 = st.columns(2)
    filtro_pais = c5.multiselect("País (exportador o importador)", paises, format_func=etq)
    solo_bil = c6.checkbox("Solo bilaterales (caen ambas direcciones)", False)

    filtro_txt = (f"tipos {', '.join(tipos)}; inicio {rango[0]}-{rango[1]}; estados {', '.join(estados)}; "
                  f"{'solo relevantes; ' if solo_rel else ''}{'solo bilaterales; ' if solo_bil else ''}"
                  f"países {', '.join(filtro_pais) or 'todos'}")
    f = ep[ep.tipo.isin(tipos) & ep.inicio.between(*rango) & ep.estado.isin(estados)]
    if solo_rel:
        f = f[f.relevante]
    if solo_bil:
        f = f[f.bilateral == True]  # noqa: E712
    if filtro_pais:
        f = f[f.i.isin(filtro_pais) | f.j.isin(filtro_pais)]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Episodios", f"{len(f):,}")
    m2.metric("Reacoplados", f"{(f.estado == 'reacoplado').mean():.0%}" if len(f) else "–")
    m3.metric("Caída mediana", f"{f.caida_max_pct.median():.0%}" if len(f) else "–")
    m4.metric("Base total (USD mm)", f"{f.base_usd.sum() / 1e6:,.0f}")

    g1, g2 = st.columns(2)
    g1.plotly_chart(px.histogram(f, x="caida_max_pct", color="tipo", nbins=40, barmode="overlay"),
                    width="stretch")
    g2.plotly_chart(px.histogram(f, x="duracion", color="estado", nbins=20), width="stretch")
    g1.plotly_chart(px.histogram(f, x="plantilla_cercana", color="tipo"), width="stretch")
    top = pd.concat([f.i, f.j]).value_counts().head(20).rename_axis("iso3").reset_index(name="episodios")
    g2.plotly_chart(px.bar(top, x="iso3", y="episodios", title="Países con más episodios"),
                    width="stretch")

    cols = ["i", "nombre_i", "j", "nombre_j", "tipo", "inicio", "base_usd", "peso_en_exp_i", "caida_max_pct",
            "anio_minimo", "reacople", "duracion", "estado", "bilateral", "provisional",
            "plantilla_cercana", "posibles_conductos"]
    st.dataframe(f.sort_values("base_usd", ascending=False)[cols], width="stretch", hide_index=True)
    st.download_button("Descargar selección (CSV)", f[cols].to_csv(index=False).encode("utf-8-sig"),
                       "episodios_filtrados.csv", "text/csv")

# ------------------------------------------------------------------ Casos de referencia
with tabs[4]:
    st.dataframe(bench, width="stretch", hide_index=True)
    hs = [f"d{h}" for h in range(5)]
    tr = []
    for row in bench.itertuples():
        e_ = ep[(ep.i == row.i) & (ep.j == row.j) & (ep.inicio == row.inicio_detectado)]
        if len(e_):
            v = e_[hs].iloc[0]
            tr += [dict(caso=f"{row.i}→{row.j} {row.inicio_detectado}", h=h, d=v[f"d{h}"]) for h in range(5)]
    tr = pd.DataFrame(tr)
    tr["cambio_%"] = np.expm1(tr.d) * 100
    st.markdown("**Trayectorias frente a la línea base (h = años desde el inicio)**")
    st.plotly_chart(px.line(tr, x="h", y="cambio_%", color="caso", markers=True)
                    .add_hline(y=0, line_color="#999"), width="stretch")

# ------------------------------------------------------------------ Asistente IA
with tabs[5]:
    sel = dict(pais=pais, i=i, j=j, f=f, filtro_txt=filtro_txt)
    sel_txt = f"país {pais}; díada {i}->{j}; episodios: {filtro_txt}"
    contexto = asi.construir_contexto(a, n, r, ep, bench, pol, sel)
    st.session_state.setdefault("chat", [])
    st.session_state.setdefault("informe", "")

    st.markdown("El asistente lee un resumen de las tablas de la app y de su selección actual en las pestañas "
                "País, Díada y Episodios (" + sel_txt + ").")
    with st.expander("Ver el contexto que recibe el modelo"):
        st.markdown(contexto)

    if not modelo:
        st.info("Ingrese su API key de Groq en la barra lateral para generar el informe y chatear.")
    else:
        cli = asi.cliente(clave)
        if st.button("Generar informe de hallazgos", type="primary"):
            try:
                st.session_state.informe = st.write_stream(asi.responder(
                    cli, modelo, contexto, [{"role": "user", "content": asi.PROMPT_INFORME}]))
            except Exception as err:
                st.error(f"Error de Groq: {err}")
        elif st.session_state.informe:
            st.markdown(st.session_state.informe)

        st.divider()
        st.subheader("Chat sobre el EDA")
        for m in st.session_state.chat:
            st.chat_message(m["role"]).markdown(m["content"])
        pregunta = st.chat_input("Pregunte por un país, una díada, un episodio o un patrón")
        if pregunta:
            st.session_state.chat.append({"role": "user", "content": pregunta})
            st.chat_message("user").markdown(pregunta)
            with st.chat_message("assistant"):
                try:
                    texto = st.write_stream(asi.responder(cli, modelo, contexto, st.session_state.chat))
                    st.session_state.chat.append({"role": "assistant", "content": texto})
                except Exception as err:
                    st.session_state.chat.pop()
                    st.error(f"Error de Groq: {err}")
        if st.session_state.chat and st.button("Borrar conversación"):
            st.session_state.chat = []
            st.rerun()

    st.divider()
    st.subheader("Exportar hallazgos")
    texto_md = asi.informe_markdown(st.session_state.informe, st.session_state.chat, modelo, sel_txt, bench, f)
    e1, e2, e3 = st.columns(3)
    e1.download_button("Informe (Markdown)", texto_md.encode("utf-8"), "hallazgos.md", "text/markdown")
    e2.download_button("Informe (HTML, imprimible a PDF)", asi.markdown_a_html(texto_md).encode("utf-8"),
                       "hallazgos.html", "text/html")
    e3.download_button("Paquete ZIP (informe, contexto y tablas)", asi.paquete_zip(
        texto_md, contexto, {"episodios_seleccion": f, "benchmarks": bench, "red_anual": r}),
        "hallazgos.zip", "application/zip")
