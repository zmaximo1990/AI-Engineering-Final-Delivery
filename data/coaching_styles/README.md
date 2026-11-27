# data/coaching_styles

Corpus de **playbooks de estilo de mentoring**: responde a **cómo** redactar la devolución (tono, longitud,
estructura) según el perfil conductual PDA del alumno. Se indexa con `doc_type=coaching_style` y `style_tags`.

El score y los criterios salen de `data/rubrics`; estos documentos **no** cambian qué se corrige, solo la forma.

## Cómo se usan en el retrieve

- Query: el campo `pda` del User (ej. "R bajo 3, E bajo 3, P alto 94, N alto 100, A bajo 10, TD 12%, MP 92%").
- Filtro: `doc_type=coaching_style`.
- Esperado: 1-2 playbooks. Para el perfil de demo (Maximo Zarza) el más relevante es
  `perfil_receptivo_analitico_estable.md`, seguido de `normas_alta.md` / `paciencia_alta.md`.

## Tipos de documento

| Tipo | Archivos | Uso |
|------|----------|-----|
| Eje dominante | `riesgo_alto`, `riesgo_bajo`, `extroversion_alta`, `extroversion_baja`, `paciencia_alta`, `paciencia_baja`, `normas_alta`, `normas_baja` | Estilo base según el/los ejes extremos del Perfil Natural. |
| Modulador | `autocontrol_alto`, `autocontrol_bajo`, `ajustes_por_indicadores_situacionales` | Se combinan con el estilo base. |
| Combinado | `perfil_receptivo_analitico_estable` | Playbook integrado derivado del reporte PDA de demo. |

## Secciones comunes

Cuándo aplicar · Lo que lo motiva y lo que le molesta · Tono · Longitud y estructura · Cómo reconocer lo
logrado · Cómo señalar errores · Frases recomendadas · Evitar · Ejemplo de devolución.

Convención de rangos: bajo 0-33, situacional 34-66, alto 67-100 (Manual de Analista, cap. 3).
