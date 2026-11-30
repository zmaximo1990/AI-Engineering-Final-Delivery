# Entrega final | Mentor virtual Analista PDA

Sistema de IA que actúa como **mentor virtual** de un curso de **Analista PDA**: clasifica la intención del usuario y resuelve consultas semánticas (RAG híbrido), consultas con tools sobre Postgres, o calificación de respuestas de desafio (texto + score de 1..10) utilizando un grafo jerárquico + HITL.

## Qué es el proyecto

Mentor del tópico **Analista PDA** (teoría de análisis conductual). Tres intents:

| Intent           | Comportamiento                                                                        |
| ---------------- | ------------------------------------------------------------------------------------- |
| `semantic_query` | RAG híbrido (vector + BM25) sobre teoría PDA. **Único camino que usa Chroma.**        |
| `tool_query`     | Agente ReAct con tools Postgres (estudiantes, respuestas, desafíos, playbooks).       |
| `grade_response` | Supervisor → retriever → `style_mapper` → `teacher` → validator → synthesizer → HITL. |

La calificación produce una `Appreciation` (`approved=false`) y espera `POST /tasks/{id}/approve` de un mentor humano (HITL).

## Arquitectura

```mermaid
flowchart LR
  client[HTTP_client] --> api[FastAPI_api]
  api -->|JobStore| redis[(Redis)]
  api -->|create_task| task_loop["asyncio.create_task @task"]
  task_loop --> lg[LangGraph]
  lg --> pg[(Postgres_dominio_y_checkpoints)]
  lg -->|solo_semantic_query| chroma[(Chroma)]
  lg --> llm[LLM_LangSmith]
```

### Runtime

- **FastAPI** acepta HTTP, crea el job en Redis y agenda `run_job` / `resume_job` con `@task` (`asyncio.create_task`) en el **mismo event loop**. Sin Celery.
- **Postgres**: dominio (`User`, `Challenge`, `ChallengeResponse`, `Appreciation`, `CoachingStyle`) + checkpoints LangGraph (`AsyncPostgresSaver`, `thread_id=job_id`).
- **Redis**: solo JobStore efímero (`PENDING` / `RUNNING` / `AWAITING_APPROVAL` / `DONE` / `FAILED`) con TTL.
- **Chroma**: índice vectorial para `semantic_query`.
- Sync inevitable (PDF / Chroma client / BM25): encapsulado en `asyncio.to_thread` (ingesta, construcción del híbrido, conteos).

### Por qué el flujo/intent `grade` no usa RAG "inline"

Forzar retrieve de playbooks por similitud generaba falsos matches entre ejes alto/bajo. El mapeo REPNA → `CoachingStyle` es **reglas + Postgres** (`style_mapper`). La spec exige RAG en el sistema; lo cubre `semantic_query`.

Buscar un usuario o un desafío por nombre es un match léxico sobre una columna corta. Un retrieve por similitud acercaría nombres parecidos ("Eje del riesgo" vs "Eje de la norma") sin identificar el registro, el mismo tipo de falso match que el de playbooks entre ejes alto y bajo.

`USE_FULLTEXT_SEARCH` arranca en `true`. `find_grade_context` busca `users.name` y `challenges.name` en la consulta con `to_tsvector` / `plainto_tsquery` (diccionario `spanish`) y `unaccent` de los dos lados. "fundamentos del PDA" exige el lexema de fundamentos. "eje del riesgo" exige las dos palabras y no arrastra los otros ejes. Sobre `users.name` ese match va en OR con `word_similarity` de `pg_trgm` (`NAME_FUZZY_THRESHOLD`, default 0.5): "Maxi" encuentra "Maximo Zarza" (0.8) y no a "Agustina De Nicola" (0). `challenges.name` no usa trigram. Cero filas es `not_found`. Más de una es `ambiguous`. `user_id`, `email` y `challenge_id` exactos siguen ganando. Con `USE_FULLTEXT_SEARCH=false` vuelve el `ILIKE`: la frase se parte en palabras de 4 caracteres o más y cada una se exige sobre `users.name` y sobre `challenges.name` ("fundamentos del PDA" queda en `fundamentos`; "Maximo Zarza" queda en `Maximo` y `Zarza`).

### Servicios Docker

`api`, `postgres:16`, `redis`, `chromadb`.

## Grafo

```mermaid
flowchart TD
  startNode([START]) --> intentClassifier
  intentClassifier -->|semantic_query| ragDirect
  intentClassifier -->|tool_query| toolAgent
  intentClassifier -->|grade_response| supervisor
  ragDirect --> endNode([END])
  toolAgent --> endNode
  supervisor -->|retriever| retrieverNode
  supervisor -->|style_mapper| styleMapper
  styleMapper --> teacher
  retrieverNode -->|contexto| supervisor
  retrieverNode -->|last_error| endNode
  teacher --> supervisor
  supervisor -->|validator| validator
  validator -->|rechazado| supervisor
  validator -->|ok_o_agotado| synthesizer
  supervisor -->|tope| synthesizer
  synthesizer -->|appreciation| hitlGate
  synthesizer -->|sin_borrador| endNode
  hitlGate --> endNode
```

- Edge fija `style_mapper` **→** `teacher` (el supervisor no elige `teacher` directo) ya que el teacher requiere del tone brief antes de armar el borrador.
- Si el retriever deja `last_error` (`user_mismatch`, `not_found`, `ambiguous` o `already_appreciated`), el grafo termina. La tarea queda `DONE` con el motivo en `error`, sin `Appreciation` nueva y sin HITL. `already_appreciated` corta la calificación cuando la respuesta ya tiene apreciación (borrador pendiente o aprobada).
- Validator: fail → supervisor hasta `MAX_SPECIALIST_RUNS`; si agota → synthesizer con `validation_passed=false`.
- Sin `draft_body` y `draft_score`, el synthesizer también termina sin insertar.
- HITL solo después de persistir la `Appreciation`.

### Estado del grafo

El grafo comparte un `TeacherState` (`api/state.py`), subclase de `MessagesState`. `initial_state(question)` abre la corrida con un `HumanMessage` y el resto de campos vacíos. Cada nodo devuelve solo los campos que cambia y LangGraph reemplaza el valor anterior.

`contributions` es la excepción: el reducer `add_contributions` concatena. Cada entrada es un `Contribution` (`agent`, `kind`, `content`). `kind` es `intent`, `route`, `retrieve`, `style`, `draft`, `validation`, `synthesis`, `rag`, `tool` o `error`. Esa lista es la bitácora que después vuelca `api/trace.log`.

| Grupo | Campos | Quién los escribe |
|-------|--------|-------------------|
| Conversación | `messages` | `initial_state` (la pregunta). Los nodos no reescriben el hilo; dejan su aporte en `contributions`. |
| Ruteo | `intent`, `next_agent`, `instruction`, `step_count`, `task_completed` | `intent_classifier` fija `intent`. El supervisor fija `next_agent`, `instruction` y `step_count`. El nodo que cierra la corrida marca `task_completed`. |
| Contexto de calificación | `response_id`, `response_body`, `challenge_id`, `challenge_name`, `challenge_description`, `challenge_rubric`, `user_id`, `user_pda` | `retriever`, desde Postgres. |
| Artefactos | `tone_brief`, `draft_body`, `draft_score`, `appreciation_id` | `style_mapper` (`ToneBrief`), `teacher` (borrador y score 1..10), `synthesizer` (id de la `Appreciation`). |
| Control | `validation_feedback`, `validation_passed`, `last_error`, `retriever_runs`, `style_mapper_runs`, `teacher_runs` | `validator` escribe el veredicto. Cada especialista incrementa su contador (tope `MAX_SPECIALIST_RUNS`). `last_error` lo dejan el retriever, el synthesizer o el HITL si la corrida no puede seguir. |
| Salida | `final_answer`, `contributions` | `rag_direct`, `tool_agent`, `synthesizer` y `hitl_gate` escriben `final_answer`. Cada nodo del grafo agrega una `Contribution`, salvo `hitl_gate`. |

### Agentes

`context.py` no es un nodo: helpers compartidos (`user_question`, `has_grade_context`, `has_tone_brief`, `public_error`).

| Nodo | Archivo | Qué hace |
|------|---------|----------|
| `intent_classifier` | `api/agents/intent_classifier.py` | Elige `semantic_query`, `tool_query` o `grade_response` (structured output, con heurística si el modelo falla). No llama tools. |
| `rag_direct` | `api/agents/rag_direct.py` | Camino de `semantic_query`. Busca en el retriever híbrido. Si la cita no sostiene el dato pedido, responde con una frase fija de abstención. Si lo sostiene, responde solo con esa cita. Termina en `END`. |
| `tool_agent` | `api/agents/tool_agent.py` | Camino de `tool_query`. Agente ReAct con tools de Postgres y `search_knowledge`. Resume el resultado y no inventa ids. Termina en `END`. |
| `supervisor` | `api/agents/supervisor.py` | Orquesta `grade_response`. Elige `retriever`, `style_mapper` o `validator` (`SupervisorDecision`: `next_agent` + `instruction`). No redacta. `normalize_route` reescribe una elección inválida (por ejemplo `teacher` directo, o `style_mapper` sin contexto). Al llegar a `MAX_SUPERVISOR_STEPS` manda al synthesizer. |
| `retriever` | `api/agents/retriever.py` | Carga rúbrica, respuesta y PDA con `get_grade_context`. Sin RAG. Si deja `last_error` (`user_mismatch`, `not_found`, `ambiguous`, `already_appreciated`), el grafo termina. |
| `style_mapper` | `api/agents/style_mapper.py` | Parsea el REPNA del PDA, rankea `CoachingStyle` (tope `STYLE_MAPPER_MAX_PLAYBOOKS`) y arma el `ToneBrief`. La arista siguiente es siempre `teacher`. |
| `teacher` | `api/agents/teacher.py` | Redacta el `TeacherDraft` (`body` + `score` 1..10) con la rúbrica, la respuesta y `ToneBrief.summary`. Vuelve al supervisor. |
| `validator` | `api/agents/validator.py` | Comprueba con Pydantic que haya contexto, `ToneBrief` y `TeacherDraft`. Válido → synthesizer. Rechazo con reintentos disponibles → supervisor. |
| `synthesizer` | `api/agents/synthesizer.py` | Inserta la `Appreciation` (`approved=false`) y deja `appreciation_id` + `final_answer`. Sin `draft_body` y `draft_score`, termina sin insertar. |
| `hitl_gate` | `api/agents/hitl_gate.py` | `interrupt` hasta `POST /tasks/{id}/approve`. Con `approved: true` marca la fila y prefija `[APPROVED]`. Con `false`, prefija `[REJECTED]` y deja `last_error`. |

### Corrida feliz para `grade_response`

Pregunta de ejemplo: calificar la respuesta de Máximo Zarza al desafío de fundamentos. El Perfil Natural de su PDA es `R 3 bajo · E 3 bajo · P 94 alto · N 100 alto · A 10 bajo` ([data/pdas/pda_maximo_zarza.md](data/pdas/pda_maximo_zarza.md)).

```mermaid
sequenceDiagram
  participant IC as intent_classifier
  participant SV as supervisor
  participant RT as retriever
  participant SM as style_mapper
  participant TC as teacher
  participant VA as validator
  participant SY as synthesizer
  participant HT as hitl_gate

  IC->>SV: grade_response
  SV->>RT: sin rubrica respuesta PDA
  RT->>SV: contexto Postgres
  SV->>SM: hay contexto sin ToneBrief
  Note over SM: parse REPNA y playbooks
  SM->>TC: ToneBrief
  Note over TC: TeacherDraft borrador
  TC->>SV: draft_body y draft_score
  SV->>VA: hay TeacherDraft y ToneBrief
  VA->>SY: validation_passed
  Note over SY: Appreciation approved false
  SY->>HT: interrupt
  HT->>HT: approve true
```

1. `intent_classifier` clasifica `grade_response` y entra al supervisor.
2. Paso 1 del supervisor: no hay contexto → `retriever` llama `get_grade_context` y carga rúbrica, respuesta y PDA. Vuelve al supervisor.
3. Paso 2: hay contexto y no hay brief → `style_mapper`. `parse_repna` lee el Perfil Natural; `select_playbooks` rankea `CoachingStyle` (el combinado `perfil_receptivo_analitico_estable` puntúa 100 en este PDA; tope `STYLE_MAPPER_MAX_PLAYBOOKS`, default 3). Arma el `ToneBrief` y, si el LLM responde, pule solo el `summary`. Edge fija hacia `teacher`.
4. `teacher` redacta el borrador con rúbrica, respuesta y `ToneBrief.summary`. Vuelve al supervisor con `draft_body` y `draft_score`.
5. Paso 3: hay draft y brief → `validator`. `ToneBrief` y `TeacherDraft` válidos → `synthesizer`.
6. `synthesizer` inserta la `Appreciation` (`approved=false`) y deja `appreciation_id` + `final_answer`.
7. `hitl_gate` interrumpe. `POST /tasks/{id}/approve` con `{"approved": true}` marca `approved=true`, prefija `[APPROVED]` y termina.

- Borrador: `teacher` (`TeacherDraft` → `draft_body` / `draft_score`).
- ToneBrief: `style_mapper`, después de que el retriever cargó el PDA.
- Appreciation: `synthesizer` (`approved=false`). La aprobación la hace el HITL.

## Intent classifier + tools

El classifier (structured output + heurística de respaldo) solo elige el intent. El id de la respuesta lo resuelve el retriever con `get_grade_context`.

Tools Postgres: `list_students`, `get_student`, `get_response`, `list_responses`, `get_challenge`, `list_coaching_styles`, `get_coaching_style`.

Tool RAG: `search_knowledge` (híbrido; `coaching_style` solo si fueron indexados).

## Pydantic

Validación en API (`TaskCreate`, `TaskView`, `ApproveBody`, `HealthResponse`), tools, `IntentClassification`, `SupervisorDecision`, `ToneBrief`, `TeacherDraft` (`score` 1..10), HITL `{approved: bool}`.

## Estructura

```text
api/                 # FastAPI + agents + RAG + jobs
  agents/            # nodos del grafo (ver catálogo) + context.py
  rag/               # extraction, chunking, ingest, vectorstore, retriever
  tools/             # domain + search_knowledge
app/                 # frontend placeholder
data/                # theory, rubrics, coaching_styles, pdas, responses, users.csv, challenges.csv, responses.csv
scripts/             # sample_mixed_intents, evaluate_rag
examples/            # capturas de corridas; no las genera el runtime
  traces_langsmith/  # screenshots de traces en LangSmith
docker-compose.yml
```

## Bootstrap / fixtures

Al arrancar `api`, si la DB/índice están vacíos:

- `data/rubrics/` es el catálogo de desafíos (un `.md` por tema: consigna implícita en el objetivo y criterios para calificar). `data/challenges.csv` lista los 16 archivos; el bootstrap guarda el `title` del frontmatter en `Challenge.name`, la columna `description` en `Challenge.description` y el cuerpo del markdown en `Challenge.rubric`.
- Un `CoachingStyle` por `data/coaching_styles/*.md`. Un coaching style es un playbook que describe como dar feedback segun el perfil PDA de la persona.
- Users desde `data/users.csv`; `User.pda` es el markdown de `data/pdas/<archivo>` indicado en la columna `pda`.
- `ChallengeResponse` desde `data/responses.csv`: email, archivo de rúbrica y markdown en `data/responses/`. Cubre a los dos usuarios en las rúbricas 01 a 05 con respuestas mixtas para el mismo desafío; el resto de los desafíos queda sin respuesta.
- Ingest Chroma: `theory` siempre; `coaching_styles` solo si `RAG_INDEX_COACHING_STYLES=true`.

## Setup / Docker

```bash
cd deliveries/endDelivery
cp .env.dist .env   # completar OPENAI_API_KEY y LANGSMITH_API_KEY
docker compose up --build
```

### Clean + reinicio

El bootstrap solo seed/ingiere si Postgres o Chroma están vacíos. Para partir de cero (borrar volúmenes e ingerir de nuevo):

```bash
cd deliveries/endDelivery
docker compose down -v
docker compose up --build
```

`-v` borra `postgres_data`, `redis_data` y `chroma_data`. Al levantar `api`, el bootstrap vuelve a:

1. Crear tablas + fixtures (users, challenges, coaching styles, responses).
2. Ingerir Chroma si `collection_count == 0` (`theory`; y coaching styles solo si `RAG_INDEX_COACHING_STYLES=true`).

Puertos publicados en el host: Postgres **5433**, Redis **6381**, Chroma **8001**, API **8000**.

Local (servicios en Compose, API en host):

```bash
docker compose up -d postgres redis chromadb
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.
uvicorn api.main:app --reload --port 8000
```

### API

Ingresando a http://127.0.0.1:8000/docs (`Swagger`) o a http://localhost:8000/redoc (`Redocs`) se podran ver la documentacion de los endpoints disponibles y que sirve como interfaz desde donde se puede probar la aplicacion facilmente.

| Método | Ruta | Qué hace |
|--------|------|----------|
| `GET` | `/health` | Postgres + Redis + Chroma |
| `POST` | `/tasks` | Encola job y devuelve `job_id` |
| `GET` | `/tasks` | Lista jobs (`?status=` opcional, `?limit=` default 100) |
| `GET` | `/tasks/{id}` | Estado / resultado de un job |
| `POST` | `/tasks/{id}/approve` | Reanuda HITL (`{"approved": true}`) |

## Métricas RAG

```bash
PYTHONPATH=. python scripts/evaluate_rag.py
PYTHONPATH=. python scripts/evaluate_rag.py -k 5
PYTHONPATH=. python scripts/evaluate_rag.py -p openai
```

El índice tiene que existir (bootstrap o ingest). El script no reingesta. Si Chroma está vacío, corta con un error.

Al inicio imprime cobertura: `collection_count`, documentos cargados, counts por `doc_type` y top sources. Después puntúa el golden set de teoría ([scripts/golden_set.json](scripts/golden_set.json), 18 preguntas) contra el retriever híbrido. Un chunk cuenta si su `source` está en `relevant_files`. La latencia es la media de esas búsquedas.

| Métrica | Qué mide | Aceptable |
|---------|----------|-----------|
| Precision@k | Chunks del top-k que vienen de un archivo esperado / k | 0.50–1.00 |
| Recall@k | Documentos esperados que aparecen en el top-k / esperados | 0.80–1.00 |
| F1@k | Media armónica de Precision@k y Recall@k de cada pregunta | 0.60–1.00 |
| MRR@k | Media de 1/rank del primer chunk relevante (0 si no hay) | 0.50–1.00 |
| Hit@k | Preguntas con al menos un documento esperado | 0.80–1.00 |

Hechos que están en los dos PDFs listan ambos archivos. Hechos de un solo PDF listan solo ese archivo. `k` default es `hybrid_k` (5). El golden set no llama al chat model; la búsqueda vectorial sí usa `OPENAI_API_KEY`.

[scripts/coaching_golden_set.json](scripts/coaching_golden_set.json) (feedback a normas altas, riesgo alto, paciencia alta y extroversión baja) se puntúa solo si `RAG_INDEX_COACHING_STYLES=true`. Con el default `false` se omite.

[scripts/unanswerable_set.json](scripts/unanswerable_set.json) (8 preguntas) pasa por la misma función que `semantic_query`. Si la cita no sostiene el dato, la respuesta es la frase fija de abstención. Una pregunta pasa si la respuesta dice que el contexto no alcanza y no matchea un patrón de alucinación. `-p` elige el proveedor de ese bloque (`openai`, `anthropic`, `gemini`). Si falta la API key, ese bloque se corta. Abstención y pass son aceptables desde 0.80. Una señal de alucinación solo es aceptable en 0.00.

Una corrida de ejemplo de estas métricas está en [Ejemplos de evidencia](#ejemplos-de-evidencia).

### Sync vía `to_thread`

| Llamada | Motivo |
|---------|--------|
| Extracción PDF / MarkItDown / pdfminer | APIs sync |
| Upsert / count Chroma HTTP client | cliente sync |
| Construcción BM25 + carga corpus | CPU sync |
| `HybridRetriever` primera build | envuelve lo anterior |

## Sample test

```bash
PYTHONPATH=. python scripts/sample_mixed_intents.py --base-url http://127.0.0.1:8000
```

Cinco solicitudes: teoría PDA; **“Cómo dar feedback a normas altas?”**; listar estudiantes/respuestas; dos calificaciones con auto-approve HITL.

Con `RAG_INDEX_COACHING_STYLES=false` (default) la pregunta de feedback puede devolver poco de playbooks; para evidencia completa: flag `true` y re-ingest (colección vacía o forzada).

## Observabilidad

LangSmith por defecto (`LANGSMITH_API_KEY`, `LANGCHAIN_PROJECT=end-delivery`). Las corridas del grafo y tools aparecen como traces.

Además, cada job se agrega a `api/trace.log` (`TRACE_LOG_PATH`, default `api/trace.log`). El archivo anota la pregunta, las contribuciones de cada nodo, los tool calls de `tool_agent` y `retriever`, la respuesta o el interrupt HITL, y el error si la corrida falla. Un approve escribe un segundo bloque (`phase=resume`) con la decisión y la respuesta final. Está en `.gitignore`. Compose lo escribe en el host porque `./api` ya está montado. En este archivo de log figuran todas las llamadas (semantic_query, tool_query, grade_response).

## Ejemplos de evidencia

El directorio [examples/](examples) guarda demostraciones de ejecuciones de evidencia. No las genera el runtime: son capturas para revisar sin levantar el stack. `api/trace.log` sigue en `.gitignore`; la muestra versionada es [examples/trace.log.example](examples/trace.log.example).

| Ruta | Qué demuestra |
|------|----------------|
| [examples/rag_evaluation.txt](examples/rag_evaluation.txt) | Salida de `scripts/evaluate_rag.py`: cobertura de Chroma, golden set (18 preguntas) y unanswerable set (8). |
| [examples/tasks.json](examples/tasks.json) | Listado tipo `GET /tasks`: jobs `DONE` (consulta semántica y tool), `DONE` con `already_appreciated` y uno en `AWAITING_APPROVAL`. |
| [examples/trace.log.example](examples/trace.log.example) | Bloque de `api/trace.log` de un `grade_response` que corta porque la apreciación ya estaba aprobada (`get_grade_context` y el error del job). |
| [examples/traces_langsmith/](examples/traces_langsmith) | Screenshots de los traces en LangSmith. |

## Variables de entorno

| Variable | Default | Rol |
|----------|---------|-----|
| `POSTGRES_USER` | `pda` | Usuario de Postgres; tiene que coincidir con `DATABASE_URL` |
| `POSTGRES_PASSWORD` | `pda` | Contraseña de Postgres; tiene que coincidir con `DATABASE_URL` |
| `POSTGRES_DB` | `pda_teacher` | Base de Postgres; tiene que coincidir con `DATABASE_URL` |
| `DATABASE_URL` | `postgresql+asyncpg://pda:pda@localhost:5433/pda_teacher` | Postgres dominio + checkpoints (host). Dentro de Compose se arma con las tres variables y `postgres:5432` |
| `REDIS_URL` | `redis://localhost:6381/0` | JobStore |
| `CHROMA_HOST` / `CHROMA_PORT` | localhost / 8001 | Vector store |
| `CHROMA_COLLECTION` | `pda_theory` | Colección |
| `LLM_PROVIDER` | openai | Chat model |
| `OPENAI_API_KEY` | — | Chat + embeddings |
| `LANGSMITH_API_KEY` | — | Tracing en LangSmith |
| `TRACE_LOG_PATH` | `api/trace.log` | Trace local por job. Gitignored. |
| `RAG_INDEX_COACHING_STYLES` | **false** | Indexar playbooks para semantic_query |
| `STYLE_MAPPER_MAX_PLAYBOOKS` | 3 | Tope de estilos al calificar |
| `MAX_SUPERVISOR_STEPS` | 8 | Tope del supervisor |
| `MAX_SPECIALIST_RUNS` | 2 | Reintentos |
| `JOB_TTL_SECONDS` | 86400 | TTL Redis jobs |
