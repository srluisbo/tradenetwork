# tradenetwork

Datos de exploración de la red global de comercio y detección de desacople y reacople.

Aplicación de Streamlit para el análisis exploratorio de la red global de exportaciones del FMI (2000–2023) y de los episodios de desacople y reacople detectados en ella. Las definiciones de variables y las reglas de detección están en `LEEME.md`.

## Estructura

| Archivo | Uso |
| --- | --- |
| `app.py` | Aplicación (pestañas: Red global, País, Díada, Episodios, Casos de referencia) |
| `asistente.py` | Asistente con Groq: contexto del EDA, chat, informe y exportación |
| `requirements.txt` | Dependencias para correr la app localmente y en Streamlit Community Cloud |
| `construir_red.py` | Reconstruye los Parquet desde `datos_crudos/` |
| `datos_crudos/` | Exportaciones bilaterales del FMI (2000–2023) y consulta GDELT de Colombia con sus socios |
| `gdelt_global_diadas.sql` | Consulta de BigQuery para la capa política global |
| `*.parquet`, `benchmarks.csv` | Datos que lee la app (unos 30 MB en total) |

## Correr la app en su computador (PowerShell, dentro de esta carpeta)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Asistente IA (Groq)

La pestaña *Asistente IA* usa un modelo de Groq para redactar un informe de hallazgos y responder preguntas sobre el EDA. El modelo recibe un resumen de las tablas de la app y de la selección actual en las pestañas País, Díada y Episodios. Ese resumen puede verse en la misma pestaña.

- Cada usuario ingresa su API key en la barra lateral (se crea en console.groq.com). La clave vive solo en la sesión del navegador.
- Opcional: para que la app use una clave propia sin pedirla, agregue `GROQ_API_KEY = "gsk_..."` en *Manage app › Settings › Secrets* de Streamlit Cloud. Así, cualquiera que abra la app consumirá esa clave.
- Exportación: informe en Markdown, en HTML (imprimible a PDF desde el navegador) o en un ZIP con el informe, el contexto enviado al modelo y las tablas en CSV.

## Publicar en Streamlit Community Cloud

1. Entre a share.streamlit.io con su cuenta de GitHub.
2. Elija *Create app* y luego *Deploy a public app from GitHub*. Indique el repositorio, la rama `main` y el archivo `app.py`.
3. En *Advanced settings*, elija Python 3.12.
4. Cada `git push` a `main` actualiza la app.

## Actualizar los datos

```
python construir_red.py
git add *.parquet *.csv
git commit -m "Actualiza datos"
git push
```
