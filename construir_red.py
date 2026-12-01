"""
Red global de exportaciones 2000-2023: base para el análisis de desacople y reacople.

Entrada (carpeta Proyecto Voces):
  - Bilateral exports networks.csv   FMI DOTS/IMTS, exportaciones FOB i->j en USD, 208 economías
  - Consulta BigQueryColombia y socios.csv   GDELT 1.0, Colombia con sus socios por mes (opcional)

Salida (Parquet, más CSV pequeños para inspección):
  aristas.parquet        t, i, j, x_usd, sh_exp_i, sh_imp_j, log_int, backbone
  nodos.parquet          t, iso3, nombre, exports, imports, pib, hhi_exp, pagerank, betweenness,
                         restriccion, comunidad, estab_comunidad
  red_anual.parquet      métricas de la red por año
  desvios.parquet        d = log_int - línea base (3 años previos), por díada dirigida y año
  episodios.parquet/csv  episodios de desacople (ruptura o erosión) y reacople
  benchmarks.csv         validación con casos de referencia
  politica_colombia_anual.parquet   capa política GDELT de Colombia, anual

Uso:  python construir_red.py --entrada "C:/REPOSITORIO LOCAL/BASES DE DATOS/Proyecto Voces" --salida "<carpeta>"
Requiere: pandas, numpy, pyarrow, networkx
"""
import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- parámetros
P = dict(
    base_anios=3,          # años de la línea base, previos al año evaluado
    min_base_usd=100e6,    # flujo medio mínimo en la línea base (filtra díadas pequeñas)
    pend_pre_min=-0.03,    # erosión: la díada venía estable o creciendo (pendiente previa >= -3 % anual)
    ruptura=np.log(0.5),   # caída de 50 % o más frente a la línea base
    inicio=np.log(0.8),    # caída mínima de 20 % en el año de inicio
    erosion_h=4,           # horizonte de la erosión gradual (s a s+4)
    erosion=np.log(0.8),   # caída acumulada de 20 % o más al final del horizonte
    reacople=0.5,          # recupera la mitad o más de los puntos log perdidos
    alfa_backbone=0.05,    # filtro de disparidad (Serrano, Boguñá y Vespignani, 2009)
    semilla=42,
)

# Casos de referencia: (exportador, importador, tipo esperado, año de inicio esperado, nota)
BENCHMARKS = [
    ("COL", "VEN", "ruptura", 2010, "Congelamiento comercial de Venezuela, julio de 2009"),
    ("VEN", "COL", "ruptura", 2010, "Mismo episodio; reacople con la reapertura de 2021-2022"),
    ("CHN", "USA", "erosion", 2019, "Aranceles de la sección 301 desde 2018"),
    ("QAT", "ARE", "ruptura", 2017, "Bloqueo a Catar, junio de 2017 a enero de 2021"),
    ("LTU", "CHN", "ruptura", 2021, "Represalia china por la oficina de Taiwán, 2021"),
    ("DEU", "RUS", "ruptura", 2022, "Sanciones tras la invasión de Ucrania"),
    ("UKR", "RUS", "ruptura", 2022, "Guerra; antes, erosión desde 2014"),
]
# Plantillas de trayectoria (d en h = 0..4) para clasificar episodios por parecido
PLANTILLAS = [("COL", "VEN", 2010), ("QAT", "ARE", 2017), ("CHN", "USA", 2019)]

NOMBRES_ND = {  # economías sin ISO3 en el archivo (#N/D)
    "Sint Maarten; Kingdom of the Netherlands": "SXM",
    "Netherlands Antilles": "ANT",
    "Serbia and Montenegro": "SCG",
    "Kosovo; Rep. of": "XKX",
}


def num(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")


# ---------------------------------------------------------------- 1. aristas
def cargar_dots(ruta):
    cols = ["i_nom", "i", "i_fmi", "j_nom", "j", "j_fmi", "t", "x", "iy", "jy",
            "xi", "pib_i", "pib_j", "r1", "r2", "r3"]
    d = pd.read_csv(ruta, sep=";", dtype=str, encoding="latin-1", names=cols, header=0)
    d = d.dropna(subset=["t"])
    d["i"] = np.where(d.i == "#N/D", d.i_nom.map(NOMBRES_ND), d.i)
    d["j"] = np.where(d.j == "#N/D", d.j_nom.map(NOMBRES_ND), d.j)
    e = pd.DataFrame({"t": d.t.astype(int), "i": d.i, "j": d.j, "x_usd": num(d.x)})
    e = e[(e.x_usd > 0) & (e.i != e.j)].dropna()
    e = e.groupby(["t", "i", "j"], as_index=False).x_usd.sum()
    nombres = pd.concat([d[["i", "i_nom"]].set_axis(["iso3", "nombre"], axis=1),
                         d[["j", "j_nom"]].set_axis(["iso3", "nombre"], axis=1)]).dropna().drop_duplicates("iso3")
    pib = pd.concat([pd.DataFrame({"t": d.t.astype(int), "iso3": d.i, "pib": num(d.pib_i)}),
                     pd.DataFrame({"t": d.t.astype(int), "iso3": d.j, "pib": num(d.pib_j)})])
    pib = pib.dropna().groupby(["t", "iso3"], as_index=False).pib.first()
    return e, nombres, pib


def agregar_medidas(e):
    X = e.groupby(["t", "i"]).x_usd.transform("sum")
    M = e.groupby(["t", "j"]).x_usd.transform("sum")
    W = e.groupby("t").x_usd.transform("sum")
    e["sh_exp_i"] = e.x_usd / X          # participación de j en las exportaciones de i
    e["sh_imp_j"] = e.x_usd / M          # participación de i en las importaciones de j
    e["log_int"] = np.log(e.x_usd * W / (X * M))  # intensidad: controla el tamaño de i y j cada año
    a_out = np.where(e.groupby(["t", "i"]).j.transform("size") > 1,
                     (1 - e.sh_exp_i) ** (e.groupby(["t", "i"]).j.transform("size") - 1), 0)
    a_in = np.where(e.groupby(["t", "j"]).i.transform("size") > 1,
                    (1 - e.sh_imp_j) ** (e.groupby(["t", "j"]).i.transform("size") - 1), 0)
    e["backbone"] = (a_out < P["alfa_backbone"]) | (a_in < P["alfa_backbone"])
    return e


# ---------------------------------------------------------------- 2. métricas de red
def metricas_red(e, nombres, pib):
    filas_n, filas_r, prev_bb, prev_com = [], [], None, None
    for t, g in e.groupby("t"):
        G = nx.DiGraph()
        G.add_weighted_edges_from(g[["i", "j", "sh_exp_i"]].itertuples(index=False, name=None))
        pr = nx.pagerank(G, alpha=0.85, weight="weight")
        bb = g[g.backbone]
        und = (pd.concat([bb[["i", "j", "x_usd"]],
                          bb[["j", "i", "x_usd"]].set_axis(["i", "j", "x_usd"], axis=1)])
               .assign(a=lambda z: z[["i", "j"]].min(axis=1), b=lambda z: z[["i", "j"]].max(axis=1))
               .groupby(["a", "b"]).x_usd.sum() / 2)
        U = nx.Graph()
        for (a, b), w in und.items():
            U.add_edge(a, b, weight=w, dist=1.0 / w)
        btw = nx.betweenness_centrality(U, weight="dist", normalized=True)
        rest = nx.constraint(U, weight="weight")
        coms = nx.community.louvain_communities(U, weight="weight", seed=P["semilla"])
        com = {v: k for k, c in enumerate(sorted(coms, key=len, reverse=True)) for v in c}
        miembros = {v: c - {v} for c in map(set, coms) for v in c}
        estab = {}
        if prev_com is not None:
            for v, m in miembros.items():
                if v in prev_com:
                    u = m | prev_com[v]
                    estab[v] = len(m & prev_com[v]) / len(u) if u else np.nan
        bb_set = set(zip(bb.i, bb.j))
        filas_r.append(dict(
            t=t, nodos=G.number_of_nodes(), aristas=G.number_of_edges(), densidad=nx.density(G),
            aristas_backbone=len(bb_set), comunidades=len(coms),
            modularidad=nx.community.modularity(U, coms, weight="weight"),
            jaccard_backbone=(len(bb_set & prev_bb) / len(bb_set | prev_bb)) if prev_bb else np.nan,
            comercio_total_usd=g.x_usd.sum()))
        hhi = g.groupby("i").sh_exp_i.apply(lambda s: (s ** 2).sum())
        for v in G.nodes:
            filas_n.append(dict(t=t, iso3=v, pagerank=pr.get(v), betweenness=btw.get(v, 0.0),
                                restriccion=rest.get(v, np.nan), comunidad=com.get(v, -1),
                                estab_comunidad=estab.get(v, np.nan), hhi_exp=hhi.get(v, np.nan)))
        prev_bb, prev_com = bb_set, miembros
    n = pd.DataFrame(filas_n)
    flujos = pd.concat([e.groupby(["t", "i"]).x_usd.sum().rename("exports").rename_axis(["t", "iso3"]),
                        e.groupby(["t", "j"]).x_usd.sum().rename("imports").rename_axis(["t", "iso3"])], axis=1)
    n = (n.merge(flujos.reset_index(), on=["t", "iso3"], how="left")
          .merge(pib, on=["t", "iso3"], how="left").merge(nombres, on="iso3", how="left"))
    cols = ["t", "iso3", "nombre", "exports", "imports", "pib", "hhi_exp", "pagerank",
            "betweenness", "restriccion", "comunidad", "estab_comunidad"]
    return n[cols], pd.DataFrame(filas_r)


# ---------------------------------------------------------------- 3. desvíos y episodios
def desvios(e):
    """d(s+h) = log_int(s+h) - media de log_int en s-3..s-1, para h = 0..erosion_h."""
    L = e.pivot_table(index=["i", "j"], columns="t", values="log_int")
    V = e.pivot_table(index=["i", "j"], columns="t", values="x_usd")
    S = e.pivot_table(index=["i", "j"], columns="t", values="sh_exp_i")
    anios, k = list(L.columns), P["base_anios"]
    out = []
    for idx in range(k, len(anios)):
        s = anios[idx]
        base = L[anios[idx - k:idx]].mean(axis=1, skipna=False)
        vbase = V[anios[idx - k:idx]].mean(axis=1, skipna=False)
        pend = (L[anios[idx - 1]] - L[anios[idx - k]]) / (k - 1)
        bsh = S[anios[idx - k:idx]].mean(axis=1)
        blk = pd.DataFrame({"s": s, "base": base, "base_usd": vbase, "base_sh_exp": bsh, "pend_pre": pend})
        for h in range(P["erosion_h"] + 1):
            if idx + h < len(anios):
                blk[f"d{h}"] = L[anios[idx + h]] - base
        out.append(blk.dropna(subset=["base"]))
    D = pd.concat(out).reset_index()
    return D[D.base_usd >= P["min_base_usd"]]


def _evaluar(serie, s, base, hasta):
    """Caída máxima y año de reacople entre s y 'hasta' (incluido)."""
    post = serie[(serie.index >= s) & (serie.index <= hasta)] - base
    minimo, anio_min, reac = 0.0, s, None
    for a, v in post.items():
        if np.isnan(v):
            continue
        if v < minimo:
            minimo, anio_min = v, a
        elif minimo < 0 and v >= minimo * (1 - P["reacople"]) and a > anio_min:
            reac = a
            break
    return minimo, anio_min, reac


def episodios(e, D):
    L = e.pivot_table(index=["i", "j"], columns="t", values="log_int")
    fin = int(L.columns.max())
    D = D.copy()
    sost = lambda c: D[c].isna() | (D[c] <= P["inicio"])
    rup = (D.d0 <= P["inicio"]) & (np.fmin(D.d0, D.d1.fillna(D.d0)) <= P["ruptura"]) & sost("d1") & sost("d2")
    dh = D[[f"d{h}" for h in range(P["erosion_h"] + 1)]].to_numpy()
    caidas = (np.diff(np.c_[np.zeros(len(D)), dh], axis=1) < 0).sum(axis=1)
    ero = (~rup) & D[f"d{P['erosion_h']}"].le(P["erosion"]) & (caidas >= 3) & (D.d0 <= 0) & \
          (D.pend_pre >= P["pend_pre_min"])
    D["tipo"] = np.select([rup, ero], ["ruptura", "erosion"], "")
    cand = D[D.tipo != ""].set_index(["i", "j"]).sort_values("s")

    filas = []
    for (i, j) in cand.index.unique():
        g, serie = cand.loc[[(i, j)]], L.loc[(i, j)]
        tomados = []  # (inicio, fin, fila)
        for tipo in ("ruptura", "erosion"):  # las rupturas tienen prioridad
            libre = -1
            for r in g[g.tipo == tipo].itertuples():
                ventana = (r.s, r.s + (2 if tipo == "ruptura" else P["erosion_h"]))
                if r.s < libre or any(ventana[0] <= b and a <= ventana[1] for a, b, _ in tomados):
                    continue
                tomados.append((r.s, r.s, r))  # el fin se fija abajo
                libre = ventana[1] + 1
        tomados.sort(key=lambda z: z[0])
        for n, (s, _, r) in enumerate(tomados):
            hasta = tomados[n + 1][0] - 1 if n + 1 < len(tomados) else fin
            minimo, anio_min, reac = _evaluar(serie, s, r.base, hasta)
            filas.append(dict(
                i=i, j=j, tipo=r.tipo, inicio=s, base_usd=r.base_usd, base_log_int=r.base,
                pend_pre=r.pend_pre, caida_max_log=minimo, caida_max_pct=np.expm1(minimo),
                anio_minimo=anio_min, reacople=reac, duracion=(reac or hasta) - s,
                estado="reacoplado" if reac else ("abierto" if hasta == fin else "seguido de otro episodio"),
                provisional=(s >= fin - (1 if r.tipo == "ruptura" else P["erosion_h"])) or (reac == fin),
                **{f"d{h}": getattr(r, f"d{h}") for h in range(P["erosion_h"] + 1)}))
    ep = pd.DataFrame(filas)
    inv = D[["i", "j", "s", "d0", "d1"]].rename(columns={"i": "j", "j": "i", "s": "inicio",
                                                      "d0": "inv_d0", "d1": "inv_d1"})
    ep = ep.merge(inv, on=["i", "j", "inicio"], how="left")
    ep["bilateral"] = ep[["inv_d0", "inv_d1"]].min(axis=1) <= P["inicio"]
    ep = ep.merge(D[["i", "j", "s", "base_sh_exp"]].rename(columns={"s": "inicio", "base_sh_exp": "peso_en_exp_i"}),
                  on=["i", "j", "inicio"], how="left")
    ep["relevante"] = (ep.base_usd >= 1e9) | (ep.peso_en_exp_i >= 0.01)
    return ep


def parecido_plantillas(ep, D):
    hs = [f"d{h}" for h in range(P["erosion_h"] + 1)]
    plant = {}
    for i, j, s in PLANTILLAS:
        f = D[(D.i == i) & (D.j == j) & (D.s == s)]
        if len(f):
            plant[f"{i}-{j} {s}"] = f[hs].iloc[0].to_numpy(dtype=float)
    def mejor(row):
        v = row[hs].to_numpy(dtype=float)
        dist = {k: np.sqrt(np.nanmean((v - p) ** 2)) for k, p in plant.items()}
        k = min(dist, key=dist.get)
        return pd.Series({"plantilla_cercana": k, "distancia_plantilla": dist[k]})
    return pd.concat([ep, ep.apply(mejor, axis=1)], axis=1)


def reruteo(e, ep, top=3):
    """Terceros k que ganan a la vez peso en las exportaciones de i y en las importaciones de j."""
    SE = e.pivot_table(index=["t", "i"], columns="j", values="sh_exp_i", fill_value=0)
    SI = e.pivot_table(index=["t", "j"], columns="i", values="sh_imp_j", fill_value=0)
    anios = sorted(e.t.unique())
    res = []
    for r in ep.itertuples():
        B = [a for a in range(r.inicio - 3, r.inicio) if a in anios]
        A = [a for a in range(r.inicio, r.inicio + 3) if a in anios]
        try:
            dik = SE.loc[(A, r.i), :].mean() - SE.loc[(B, r.i), :].mean()
            dkj = SI.loc[(A, r.j), :].mean() - SI.loc[(B, r.j), :].mean()
        except KeyError:
            res.append(""); continue
        sc = pd.concat([dik, dkj], axis=1).fillna(0).drop([r.i, r.j], errors="ignore").min(axis=1)
        sc = sc[sc > 0].nlargest(top)
        res.append("; ".join(f"{k} ({v*100:.1f} pp)" for k, v in sc.items()))
    ep["posibles_conductos"] = res
    return ep


def validar_benchmarks(ep, D):
    filas = []
    for i, j, tipo, anio, nota in BENCHMARKS:
        f = ep[(ep.i == i) & (ep.j == j)]
        cerca = f.iloc[(f.inicio - anio).abs().argsort()[:1]] if len(f) else f
        en_base = len(D[(D.i == i) & (D.j == j)]) > 0
        filas.append(dict(
            i=i, j=j, nota=nota, tipo_esperado=tipo, inicio_esperado=anio,
            detectado=bool(len(cerca) and abs(int(cerca.inicio.iloc[0]) - anio) <= 1),
            tipo_detectado=cerca.tipo.iloc[0] if len(cerca) else "",
            inicio_detectado=int(cerca.inicio.iloc[0]) if len(cerca) else None,
            caida_max_pct=round(float(cerca.caida_max_pct.iloc[0]) * 100, 1) if len(cerca) else None,
            reacople=cerca.reacople.iloc[0] if len(cerca) else None,
            diada_supera_umbral=en_base))
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- 4. capa política de Colombia
def politica_colombia(ruta):
    g = pd.read_csv(ruta)
    g = g[g.fuente == "GDELT1"].copy()
    g["t"] = g.mes // 100
    cols = ["ev_todos", "ev_estatal", "ev_estatal_deporte", "coop_verbal", "coop_material",
            "conf_verbal", "conf_material", "goldstein_suma", "articulos"]
    a = g.groupby(["t", "socio"], as_index=False)[cols].sum()
    tot = g.drop_duplicates(["mes"]).groupby("t").col_estatal_sin_deporte.sum().rename("col_total")
    a = a.join(tot, on="t")
    n = a[["coop_verbal", "coop_material", "conf_verbal", "conf_material"]].sum(axis=1)
    a["eventos"] = n
    a["prop_conflicto"] = (a.conf_verbal + a.conf_material) / n.replace(0, np.nan)
    a["goldstein_medio"] = a.goldstein_suma / n.replace(0, np.nan)
    a["prominencia_x1000"] = 1000 * n / a.col_total
    a.insert(1, "i", "COL")
    return a.rename(columns={"socio": "j"})


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default=str(Path(__file__).parent / "datos_crudos"))
    ap.add_argument("--salida", default=str(Path(__file__).parent))
    a = ap.parse_args()
    ent, sal = Path(a.entrada), Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)

    e, nombres, pib = cargar_dots(ent / "Bilateral exports networks.csv")
    e = agregar_medidas(e)
    e.to_parquet(sal / "aristas.parquet", index=False)
    print("aristas", e.shape, e.t.min(), e.t.max(), "economías", e.i.nunique())

    n, r = metricas_red(e, nombres, pib)
    n.to_parquet(sal / "nodos.parquet", index=False)
    r.to_parquet(sal / "red_anual.parquet", index=False)
    print("nodos", n.shape, "red_anual", r.shape)

    D = desvios(e)
    D.to_parquet(sal / "desvios.parquet", index=False)
    ep = episodios(e, D)
    ep = parecido_plantillas(ep, D)
    ep = reruteo(e, ep)
    ep = ep.merge(nombres.rename(columns={"iso3": "i", "nombre": "nombre_i"}), on="i", how="left") \
           .merge(nombres.rename(columns={"iso3": "j", "nombre": "nombre_j"}), on="j", how="left")
    ep.to_parquet(sal / "episodios.parquet", index=False)
    ep.to_csv(sal / "episodios.csv", index=False, encoding="utf-8-sig")
    print("episodios", ep.shape, ep.tipo.value_counts().to_dict())

    b = validar_benchmarks(ep, D)
    b.to_csv(sal / "benchmarks.csv", index=False, encoding="utf-8-sig")
    print(b[["i", "j", "inicio_esperado", "detectado", "tipo_detectado", "inicio_detectado",
             "caida_max_pct", "reacople"]].to_string(index=False))

    rg = ent / "Consulta BigQueryColombia y socios.csv"
    if rg.exists():
        politica_colombia(rg).to_parquet(sal / "politica_colombia_anual.parquet", index=False)


if __name__ == "__main__":
    main()
