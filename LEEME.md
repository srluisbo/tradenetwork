# Red global de exportaciones: base para desacople y reacople

Fuente principal: `Bilateral exports networks.csv` (FMI, exportaciones FOB en USD), 2000–2023. Son 211 economías y 563.255 aristas dirigidas i→j.
Capa política disponible: GDELT 1.0 de Colombia con sus socios, en forma anual. La capa global se obtiene con `gdelt_global_diadas.sql`.
Para reconstruir todo: `python construir_red.py` (lee `datos_crudos/` y escribe en la raíz del repositorio) (pandas, numpy, pyarrow, networkx; unos 2 minutos).

## Archivos

| Archivo | Unidad | Variables principales |
| --- | --- | --- |
| aristas.parquet | díada dirigida × año | x_usd; sh_exp_i (peso de j en las exportaciones de i); sh_imp_j (peso de i en las importaciones de j); log_int (intensidad: x·W / (X_i·M_j)); backbone (filtro de disparidad, α = 0,05) |
| nodos.parquet | país × año | exports, imports, pib, hhi_exp, pagerank (sobre sh_exp_i), betweenness y restriccion de Burt (sobre el backbone), comunidad (Louvain), estab_comunidad (Jaccard de los compañeros de comunidad frente a t−1) |
| red_anual.parquet | año | densidad, aristas del backbone, número de comunidades, modularidad, jaccard_backbone (estabilidad de la estructura frente a t−1) |
| desvios.parquet | díada dirigida × año s | d0…d4 = log_int(s+h) menos la media de s−3…s−1; base_usd; base_sh_exp; pend_pre |
| episodios.parquet / .csv | episodio | tipo, inicio, caída máxima, año del mínimo, reacople, estado, bilateral, peso_en_exp_i, relevante, plantilla_cercana, posibles_conductos |
| benchmarks.csv | caso de referencia | detección frente al año y tipo esperados |
| politica_colombia_anual.parquet | Colombia–socio × año | eventos estatales, prop_conflicto, goldstein_medio, prominencia_x1000 |

## Reglas de detección (parámetros en `P`, al inicio del script)

- **Intensidad.** Controla cada año el tamaño exportador de i y el importador de j. Un cambio en log_int refleja un cambio propio de la díada.
- **Ruptura.** La caída es de al menos 20 % frente a la línea base en el año s, llega al 50 % en s o s+1 y se sostiene en s+1 y s+2. Las rupturas tienen prioridad sobre las erosiones.
- **Erosión.** La caída acumulada es de al menos 20 % en s+4, con tres o más años de descenso entre s y s+4. La díada debía venir estable o creciendo (pendiente previa ≥ −3 % anual), lo que separa el quiebre de tendencia del declive secular.
- **Reacople.** El vínculo recupera la mitad de los puntos log perdidos hasta su mínimo.
- **Filtros.** El flujo medio en la línea base es de USD 100 millones o más. `relevante` marca los episodios con base de USD 1.000 millones o más, o con 1 % o más de las exportaciones de i.
- **provisional.** Marca los episodios cuya ventana de verificación pasa de 2023.
- **posibles_conductos.** Lista los terceros k que, entre s−3…s−1 y s…s+2, ganan peso a la vez en las exportaciones de i y en las importaciones de j (en puntos porcentuales).
- **plantilla_cercana.** Indica la trayectoria de referencia más parecida (RMSE de d0…d4): COL→VEN 2010, QAT→ARE 2017 (ruptura con reacople) o CHN→USA 2019 (erosión).

## Validación

Los siete casos de referencia aparecen detectados, con el año esperado ±1:

| Caso | Tipo | Inicio | Caída máxima | Reacople |
| --- | --- | --- | --- | --- |
| COL→VEN | ruptura | 2010 | −77 % | 2023 |
| VEN→COL | ruptura | 2009 | −90 % | 2021 |
| CHN→USA | erosión | 2019 | −23 % | abierto |
| QAT→ARE | ruptura | 2017 | −66 % | 2021 |
| LTU→CHN | ruptura | 2021 | −73 % | abierto |
| DEU→RUS | ruptura | 2022 | −64 % | abierto |
| UKR→RUS | ruptura | 2021 | −77 % | abierto |

Resultado global: 6.009 episodios en 6.708 díadas evaluadas (2.902 rupturas y 3.107 erosiones). De ellos, 3.064 son relevantes.

## Cautelas

- El detector registra cualquier desacople y deja sin resolver su causa. Entre las rupturas más grandes hay episodios políticos (Rusia 2022, Venezuela–EE. UU. 2019, Irán–India 2019) y también choques de mercado (petróleo africano a EE. UU. con el auge del esquisto, 2012) y movimientos de oro (Suiza, Hong Kong). La capa política global es la que separa unos de otros.
- Los valores con notación científica en el CSV de origen traen seis cifras significativas.
- DOTS usa datos espejo y estimaciones del FMI para quienes reportan poco (Venezuela, Cuba).
- Para el reruteo por producto solo hay BACI 2022–2024 en la carpeta: alcanza para episodios recientes (Rusia 2022). Para años anteriores hay que descargar BACI HS92 completo.
