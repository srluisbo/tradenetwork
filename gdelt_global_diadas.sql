-- =============================================================================
-- Red global · capa política: GDELT 1.0, todas las díadas de países, por año
-- =============================================================================
-- Misma muestra estatal y mismo filtro de deportes que gdelt_agregado_socios.sql,
-- ahora para todos los pares de países (Actor1 -> Actor2, dirigido).
-- Agrega por año para que el resultado sea pequeño (del orden de 150.000 a 250.000
-- filas). Guardar como: gdelt1_diadas_anual.csv en la carpeta Proyecto Voces.
--
-- Costo: lee las mismas columnas que la consulta A de Colombia, más EventRootCode.
-- Revise el estimado antes de ejecutar. Variante ligera: reemplace el bloque
-- deporte por  FALSE AS deporte,  para dejar de leer SOURCEURL.
-- Nota: antes de abril de 2013 GDELT 1.0 proviene del archivo histórico, con otra
-- mezcla de fuentes; compare niveles entre años con prudencia (use proporciones).
-- =============================================================================
WITH base AS (
  SELECT
    DIV(MonthYear, 100) AS t,
    Actor1CountryCode AS i,
    Actor2CountryCode AS j,
    IsRootEvent = 1
      AND IFNULL(Actor1Type1Code, '') IN ('', 'GOV')
      AND IFNULL(Actor2Type1Code, '') IN ('', 'GOV') AS estatal,
    -- >>> bloque deporte
    REGEXP_CONTAINS(LOWER(IFNULL(SOURCEURL, '')),
      r'sport|deport|futbol|football|soccer|fifa|conmebol|copa-america|copaamerica|tennis|tenis|ciclismo|cycling|beisbol|baseball|boxeo|boxing|olympic|olimpic|atletismo|athletics|motogp'
    ) AS deporte,
    -- <<< fin bloque deporte
    QuadClass,
    EventRootCode,
    GoldsteinScale,
    NumArticles,
    AvgTone
  FROM `gdelt-bq.full.events`
  WHERE MonthYear BETWEEN 200001 AND 202512
    AND Actor1CountryCode IS NOT NULL
    AND Actor2CountryCode IS NOT NULL
    AND Actor1CountryCode != Actor2CountryCode
)
SELECT
  t, i, j,
  COUNT(*) AS ev_todos,
  COUNTIF(estatal AND NOT deporte) AS ev_estatal,
  COUNTIF(estatal AND NOT deporte AND QuadClass = 1) AS coop_verbal,
  COUNTIF(estatal AND NOT deporte AND QuadClass = 2) AS coop_material,
  COUNTIF(estatal AND NOT deporte AND QuadClass = 3) AS conf_verbal,
  COUNTIF(estatal AND NOT deporte AND QuadClass = 4) AS conf_material,
  COUNTIF(estatal AND NOT deporte AND EventRootCode = '16') AS reduce_relaciones,
  COUNTIF(estatal AND NOT deporte AND EventRootCode = '17') AS coercion,
  ROUND(SUM(IF(estatal AND NOT deporte, GoldsteinScale, 0)), 2) AS goldstein_suma,
  SUM(IF(estatal AND NOT deporte, NumArticles, 0)) AS articulos,
  ROUND(SUM(IF(estatal AND NOT deporte, AvgTone, 0)), 2) AS tono_suma
FROM base
GROUP BY t, i, j
HAVING ev_estatal > 0
ORDER BY t, i, j;
