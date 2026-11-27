# data/rubrics

Corpus de **rúbricas** del curso "Analista PDA": responde a **qué** corregir en cada desafío.
Se indexa con `doc_type=rubric` y `theme=<valor del frontmatter>`.

## Convenciones

- Un archivo por subtema. El frontmatter YAML trae `doc_type`, `theme`, `title`, `source` y `keywords`
  (la ingesta debe copiarlos a la metadata de cada chunk).
- Secciones fijas (pensadas para chunking por encabezado `##`):
  1. Objetivo de aprendizaje
  2. Conceptos clave que la respuesta debe dominar (material de referencia)
  3. Criterios de evaluación (pesos que suman **10 puntos**, alineados con `score` 1-10)
  4. Niveles de desempeño
  5. Errores frecuentes a señalar
  6. Ejemplos de consignas asociadas (sirven también para generar `Challenge` en fixtures)

## Índice de temas

| Archivo | theme |
|---------|-------|
| 01_fundamentos_teoricos_marston.md | fundamentos_teoricos |
| 02_administracion_formulario_pda.md | administracion_formulario |
| 03_eje_riesgo.md | eje_riesgo |
| 04_eje_extroversion.md | eje_extroversion |
| 05_eje_paciencia.md | eje_paciencia |
| 06_eje_normas.md | eje_normas |
| 07_eje_autocontrol.md | eje_autocontrol |
| 08_ejes_combinados_lineas_integracion.md | ejes_combinados |
| 09_intensidad_eje_y_perfil.md | intensidad |
| 10_indicadores_energia.md | energia |
| 11_toma_de_decisiones.md | toma_de_decisiones |
| 12_perfil_natural_vs_adaptado.md | natural_vs_adaptado |
| 13_consistencia_y_validez_del_reporte.md | consistencia |
| 14_perfiles_de_referencia.md | perfiles_de_referencia |
| 15_guia_interpretacion_y_feedback.md | interpretacion_y_feedback |
| 16_fiabilidad_y_validez_psicometrica.md | aval_cientifico |

Fuentes: "Manual de Analista 2023" y "Informe Técnico PDA Assessment" (PDA International). El contenido está
resumido y parafraseado con fines educativos para el proyecto del curso.
