"""Asistente LLM (Groq) para describir y discutir el EDA de la red global de exportaciones."""
import io
import zipfile
from datetime import datetime

import markdown as md
import numpy as np
import pandas as pd

MODELOS_PREFERIDOS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "moonshotai/kimi-k2-instruct",
                      "qwen/qwen3-32b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
EXCLUIR = ("whisper", "tts", "guard", "playai", "orpheus", "compound", "prompt")

SISTEMA = """Eres un analista de redes de comercio internacional que acompaña a un investigador en negocios
internacionales. Trabajas solo con el CONTEXTO que sigue, que resume el análisis exploratorio de una
aplicación de Streamlit sobre la red global de exportaciones del FMI (2000-2023) y los episodios de
desacople (ruptura o erosión) y reacople detectados en ella.

Reglas:
- Responde en el idioma del usuario, con prosa académica directa, sin lenguaje promocional.
- Cita las cifras del contexto (años, porcentajes, montos) y di de qué tabla salen.
- Si el contexto carece de un dato, dilo y sugiere qué pestaña o filtro de la app lo mostraría.
- El detector registra caídas de intensidad comercial; la causa (política, de mercado o de reporte)
  queda sin identificar salvo que el contexto traiga la capa política. Evita verbos causales sin esa evidencia.
- Señala cuando un resultado es provisional (ventana que pasa de 2023) o depende de datos espejo.
"""

PROMPT_INFORME = """Redacta un informe de hallazgos del análisis exploratorio, en Markdown, con estas secciones:
1. Estructura de la red global (evolución de comunidades, modularidad y estabilidad del backbone).
2. Desacople y reacople en la red (cuántos episodios, cuándo se concentran, tipos, tasa de reacople).
3. Casos de referencia (qué tan bien los detecta el método y qué muestran sus trayectorias).
4. Selección actual del usuario (país, díada y filtro de episodios).
5. Limitaciones y siguientes análisis sugeridos.
Usa encabezados de nivel 2, párrafos breves y tablas solo cuando ordenen cifras. Extensión: 600 a 900 palabras."""


# ------------------------------------------------------------------ Groq
def cliente(api_key):
    from groq import Groq
    return Groq(api_key=api_key)


def modelos_disponibles(cli):
    ids = sorted(m.id for m in cli.models.list().data if not any(x in m.id for x in EXCLUIR))
    pref = [m for m in MODELOS_PREFERIDOS if m in ids]
    return pref + [m for m in ids if m not in pref]


def responder(cli, modelo, contexto, historial, max_turnos=10, temperatura=0.2):
    """Devuelve un generador de texto (streaming) con la respuesta del modelo."""
    mensajes = [{"role": "system", "content": SISTEMA + "\n\nCONTEXTO\n" + contexto}]
    mensajes += historial[-2 * max_turnos:]
    flujo = cli.chat.completions.create(model=modelo, messages=mensajes, temperature=temperatura,
                                        max_tokens=2000, stream=True)
    for trozo in flujo:
        delta = trozo.choices[0].delta.content if trozo.choices else None
        if delta:
            yield delta


# ------------------------------------------------------------------ contexto
def tabla(df, cols=None, n=None, decimales=3):
    """Tabla compacta en formato Markdown, sin dependencias externas."""
    d = df[cols] if cols else df
    d = d.head(n) if n else d
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(decimales)
    filas = ["| " + " | ".join(map(str, d.columns)) + " |", "| " + " | ".join("---" for _ in d.columns) + " |"]
    filas += ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |"
              for r in d.itertuples(index=False)]
    return "\n".join(filas)


def _ep_resumen(e):
    e = e.copy()
    e["base_usd_mm"] = (e.base_usd / 1e6).round(0)
    e["caida_%"] = (e.caida_max_pct * 100).round(0)
    e["reacople"] = e.reacople.astype("Int64")
    return e


def construir_contexto(a, n, r, ep, bench, pol, sel):
    """sel: dict con pais, i, j y el DataFrame filtrado de episodios (f) con la descripción de sus filtros."""
    partes = []
    partes.append("## Datos y reglas\nFMI, exportaciones bilaterales FOB en USD, 2000-2023, ~210 economías. "
                  "Intensidad = x·W/(Xi·Mj). Ruptura: caída >=50 % de la intensidad frente a la media de los 3 años "
                  "previos, sostenida. Erosión: caída acumulada >=20 % en 5 años tras una tendencia previa estable. "
                  "Reacople: recupera la mitad de lo perdido. Relevante: base >= USD 1.000 mm o >= 1 % de las "
                  "exportaciones del país.")
    rr = r.assign(comercio_bn=(r.comercio_total_usd / 1e9).round(0))
    partes.append("## Red global por año (red_anual)\n" + tabla(
        rr, ["t", "comunidades", "modularidad", "jaccard_backbone", "aristas_backbone", "comercio_bn"]))

    rel = ep[ep.relevante]
    resumen = (f"Episodios: {len(ep)} (rupturas {int((ep.tipo == 'ruptura').sum())}, erosiones "
               f"{int((ep.tipo == 'erosion').sum())}); relevantes: {len(rel)}; reacoplados entre relevantes: "
               f"{(rel.estado == 'reacoplado').mean():.0%}; caída mediana entre relevantes: {rel.caida_max_pct.median():.0%}.")
    por_anio = rel.pivot_table(index="inicio", columns="tipo", values="i", aggfunc="size", fill_value=0).reset_index()
    partes.append("## Episodios (episodios)\n" + resumen + "\n\nRelevantes por año de inicio:\n" + tabla(por_anio))
    cols = ["i", "j", "tipo", "inicio", "base_usd_mm", "caida_%", "reacople", "estado", "bilateral", "posibles_conductos"]
    partes.append("Rupturas relevantes de mayor base:\n" + tabla(
        _ep_resumen(rel[rel.tipo == "ruptura"].nlargest(20, "base_usd")), cols))
    partes.append("Erosiones relevantes de mayor base:\n" + tabla(
        _ep_resumen(rel[rel.tipo == "erosion"].nlargest(12, "base_usd")), cols))
    partes.append("## Casos de referencia (benchmarks)\n" + tabla(
        bench, ["i", "j", "tipo_esperado", "inicio_esperado", "detectado", "tipo_detectado", "inicio_detectado",
                "caida_max_pct", "reacople"]))

    # selección actual
    p = sel.get("pais")
    if p:
        np_ = n[n.iso3 == p].sort_values("t")
        ult = int(a.t.max())
        dest = a[(a.t == ult) & (a.i == p)].nlargest(5, "x_usd").assign(sh=lambda z: (z.sh_exp_i * 100).round(1))
        partes.append(f"## Selección: país {p}\nMétricas (nodos), años seleccionados:\n" + tabla(
            np_[np_.t.isin([2000, 2005, 2010, 2015, 2019, 2021, 2023])],
            ["t", "pagerank", "betweenness", "restriccion", "hhi_exp", "comunidad", "estab_comunidad"], decimales=4)
            + f"\n\nPrincipales destinos en {ult} (% de sus exportaciones):\n" + tabla(dest, ["j", "sh"])
            + "\n\nEpisodios relevantes en que participa:\n" + tabla(
                _ep_resumen(ep[((ep.i == p) | (ep.j == p)) & ep.relevante].nlargest(12, "base_usd")), cols))
    i, j = sel.get("i"), sel.get("j")
    if i and j:
        d = a[((a.i == i) & (a.j == j)) | ((a.i == j) & (a.j == i))].copy()
        d["dir"] = d.i + "->" + d.j
        piv = d.pivot_table(index="t", columns="dir", values="log_int").round(2).reset_index()
        usd = d.pivot_table(index="t", columns="dir", values="x_usd").div(1e6).round(0)
        usd.columns = [f"{c}_usd_mm" for c in usd.columns]
        piv = piv.merge(usd.reset_index(), on="t")
        partes.append(f"## Selección: díada {i}-{j}\nIntensidad (log_int) y valor por año:\n" + tabla(piv)
                      + "\n\nEpisodios de la díada:\n" + tabla(
                          _ep_resumen(ep[((ep.i == i) & (ep.j == j)) | ((ep.i == j) & (ep.j == i))]), cols))
        if "COL" in (i, j):
            s = j if i == "COL" else i
            pc = pol[pol.j == s]
            if len(pc):
                partes.append(f"Capa política GDELT Colombia-{s}:\n" + tabla(
                    pc, ["t", "eventos", "prop_conflicto", "goldstein_medio", "prominencia_x1000"]))
    f = sel.get("f")
    if f is not None:
        partes.append(f"## Selección: filtro de episodios ({sel.get('filtro_txt', '')})\n"
                      f"{len(f)} episodios; reacoplados {(f.estado == 'reacoplado').mean() if len(f) else 0:.0%}; "
                      f"caída mediana {f.caida_max_pct.median() if len(f) else 0:.0%}.\nPrimeros por base:\n"
                      + tabla(_ep_resumen(f.nlargest(15, "base_usd")), cols))
    return "\n\n".join(partes)


# ------------------------------------------------------------------ exportación
def informe_markdown(informe, chat, modelo, sel_txt, bench, f):
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    partes = [f"# Hallazgos: red global de exportaciones, desacople y reacople\n\n{fecha} · modelo: {modelo or 'sin LLM'}"
              f"\n\nSelección: {sel_txt}"]
    if informe:
        partes.append("## Informe generado\n\n" + informe)
    partes.append("## Anexo A. Casos de referencia\n\n" + tabla(
        bench, ["i", "j", "inicio_esperado", "detectado", "tipo_detectado", "inicio_detectado", "caida_max_pct", "reacople"]))
    if f is not None and len(f):
        partes.append("## Anexo B. Episodios de la selección (20 de mayor base)\n\n" + tabla(
            _ep_resumen(f.nlargest(20, "base_usd")),
            ["i", "j", "tipo", "inicio", "base_usd_mm", "caida_%", "reacople", "estado", "posibles_conductos"]))
    if chat:
        conv = "\n\n".join(f"**{'Usuario' if m['role'] == 'user' else 'Asistente'}:** {m['content']}" for m in chat)
        partes.append("## Anexo C. Conversación\n\n" + conv)
    partes.append("Fuente: FMI, exportaciones bilaterales; GDELT 1.0 para la capa política de Colombia. "
                  "Texto generado con apoyo de un modelo de lenguaje a partir de las tablas de la aplicación.")
    return "\n\n".join(partes)


def markdown_a_html(texto):
    cuerpo = md.markdown(texto, extensions=["tables"])
    return ("<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'><title>Hallazgos</title><style>"
            "body{font-family:Arial,sans-serif;max-width:860px;margin:2rem auto;line-height:1.5;color:#222}"
            "table{border-collapse:collapse;font-size:.85rem;margin:1rem 0}th,td{border:1px solid #ccc;"
            "padding:4px 8px;text-align:left}th{background:#f2f2f2}</style></head><body>" + cuerpo + "</body></html>")


def paquete_zip(texto_md, contexto, tablas):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("hallazgos.md", texto_md)
        z.writestr("hallazgos.html", markdown_a_html(texto_md))
        z.writestr("contexto_enviado_al_modelo.md", contexto)
        for nombre, df in tablas.items():
            z.writestr(f"{nombre}.csv", df.to_csv(index=False).encode("utf-8-sig"))
    return buf.getvalue()
