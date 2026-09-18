# AI Clinical Operations Coordinator

A **non-diagnostic** assistant for healthcare administrative work: summarising documentation, detecting missing
pre-visit information, and drafting admin notes. It enforces role-based access, de-identifies PHI before any
LLM call, and keeps every AI output in a **human approval queue** until someone signs off.

## Quick start

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8765
```

Open http://localhost:8765. Demo data is seeded on first start. Every demo account uses the password `Password123!`:

| User | Role | Scope |
|---|---|---|
| `coord.rivera` / `coord.nguyen` | Coordinator | Cardiology / Oncology |
| `dr.patel` / `dr.okafor` | Clinician (can approve) | Cardiology / Oncology |
| `auditor` | Compliance auditor | All departments, masked data only |
| `admin` | Administrator | Everything |

The first start downloads three Hugging Face models (~0.9 GB, see below). Run `python -m scripts.download_models`
to fetch them ahead of time.

API docs: http://localhost:8765/docs · Health and active models: http://localhost:8765/api/health ·
Tests: `python -m pytest` (fast, offline) and `python -m pytest -m hf` (real models) ·
Reset the demo data: `python -m scripts.reset_demo`

**Demo flow:** sign in as `coord.rivera` → **Bottlenecks** → *Scan & queue*, or open a patient and run an AI task →
sign out → sign in as `dr.patel` → **Review queue** → approve, edit or reject, and check the quality scores on the
task → **Quality & feedback** → sign in as `auditor` → **Audit trail**. To try the integrations, sign in as
`coord.rivera` → **Integrations** → process the sample HL7 message, or paste `samples/fhir_bundle_cardiology.json`.

## Architecture

```
Browser portal (app/static)  ──►  FastAPI  (JWT OAuth2 + RBAC dependency on every route)
                                      │
     ┌────────────────────────────────┼─────────────────────────────────┐
     ▼                                ▼                                 ▼
Authorization & audit            Data / RAG                     AI workflows
 rbac.py   roles→permissions      rag/parser.py   PDF/text        rules.py        bottleneck engine
           + department scope     phi.py          de-identify     llm/orchestrator prompts, schema
 audit.py  hash-chained log       rag/store.py    chunk+embed      llm/providers   mock | Claude | Ollama
 crypto.py field-level encryption  PostgreSQL/SQLite               workflows.py    task lifecycle
                                      │                                 │
                                      └──────────────┬──────────────────┘
                                                     ▼
                              HITL queue: QUEUED → RUNNING → PENDING_REVIEW → APPROVED / REJECTED
```

### How a request flows
1. **AuthN/AuthZ:** the JWT identifies the user. `require(Permission.X)` checks the role, and
   `get_authorized_patient` checks department scope. An out-of-scope record returns 404, so its existence isn't
   leaked. Denied attempts are audited.
2. **Context:** the rules engine computes findings. Retrieval is **pre-filtered by department and patient** before
   the similarity search runs.
3. **De-identification:** the patient's own identifiers (name, MRN, DOB, phone, email, address, member ID) and
   regex-detected Safe Harbor classes (SSN, phones, emails, dates, ZIPs, titled names, addresses) are replaced with
   tokens like `[PATIENT_NAME]` or `[PHONE_D3_1]`. A **leak detector blocks the LLM call** if any direct identifier
   survives.
4. **Generation:** the prompt requires schema-conformant JSON (a forced tool call for Claude, a JSON-schema
   `format` for Ollama). Invalid output is retried with the validation error fed back.
5. **Guardrails:** outputs are scanned for diagnostic or treatment language and for invented placeholders. Flags
   are shown to the reviewer; they are not silently fixed.
6. **HITL:** the task waits in `PENDING_REVIEW`. Reviewers with `phi:view` see identifiers re-inserted. Auditors
   see the masked version. **Separation of duties:** a requester cannot approve their own task. Edits are
   validated against the schema, re-masked, and scored for similarity to the AI draft (the feedback loop).
7. **Audit:** logins, views, PHI reveals, AI runs and decisions are appended to a SHA-256 hash chain.
   `GET /api/audit/verify` detects edited, deleted or reordered rows.

### Roles
| Permission | admin | clinician | coordinator | auditor |
|---|:-:|:-:|:-:|:-:|
| read patients / view PHI | ✓ | ✓ | ✓ | |
| edit patients & appointments | ✓ | | ✓ | |
| upload documents, run AI tasks | ✓ | ✓ | ✓ | |
| **approve / reject AI output** | ✓ | ✓ | | |
| review queue & metrics (read) | ✓ | ✓ | queue only | ✓ (masked) |
| audit log, manage users | ✓ | | | audit only |

## Configuration (`.env`, see `.env.example`)

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./clinops.db` | `postgresql+psycopg2://…` for production |
| `LLM_PROVIDER` | `mock` | `anthropic` (set `ANTHROPIC_API_KEY`), `ollama` (self-hosted), or `huggingface` (HF Inference API with `HF_TOKEN`, or your own TGI server via `HF_BASE_URL`) |
| `EMBEDDING_BACKEND` / `EMBEDDING_MODEL` | `sentence-transformers` / `all-MiniLM-L6-v2` | `hashing` needs no model |
| `PHI_NER_MODEL` | `obi/deid_roberta_i2b2` | Empty disables the NER masking pass |
| `NLI_MODEL` | `cross-encoder/nli-deberta-v3-xsmall` | `…-v3-base` gives better recall but is slower |
| `FIELD_ENCRYPTION_KEY` | derived from `JWT_SECRET` | **Set a real Fernet key in production** |
| `JWT_SECRET` | dev value | **Change in production** |
| `TASK_EXECUTION` | `background` | `sync` runs tasks inline |
| `AUTO_MIGRATE` | `true` | Run `alembic upgrade head` on startup |
| `FHIR_BASE_URL`, `FHIR_BEARER_TOKEN` | empty | FHIR R4 server for `/fhir/sync` |
| `FHIR_MRN_SYSTEM` | empty | `identifier.system` holding the MRN (empty = identifier typed `MR`) |
| `EVAL_MODE` | `heuristic` | `llm` uses `LLM_PROVIDER` as the RAGAS judge |
| `ALLOW_SELF_APPROVAL` | `false` | Separation-of-duties switch |

The `mock` provider is deterministic and offline, so the whole system runs and the tests pass with no API key.

### Docker (PostgreSQL + optional local LLM)
```bash
cp .env.example .env
docker compose up --build                       # API + Postgres
docker compose --profile local-llm up -d        # + Ollama; then: docker compose exec ollama ollama pull llama3.1
```

## Endpoints
| Method & path | Purpose |
|---|---|
| `POST /api/auth/token`, `GET /api/auth/me` | Login, current user and permissions |
| `GET/POST /api/patients`, `GET /api/patients/{id}`, `POST /api/patients/{id}/appointments`, `PATCH /api/appointments/{id}` | Patient records |
| `POST /api/documents` (multipart), `GET /api/documents[/{id}?reveal=true]` | Ingestion; masked text by default |
| `POST /api/ai/tasks` | Queue `summary` / `missing_info` / `admin_note` |
| `GET /api/reviews`, `GET /api/reviews/{id}`, `POST /api/reviews/{id}/decision` | HITL queue |
| `GET /api/reviews/metrics` | Acceptance, edit and rejection rates per task type |
| `GET /api/rules/bottlenecks`, `POST /api/rules/scan` | Rules engine; the scan auto-queues readiness checks |
| `GET /api/audit`, `GET /api/audit/verify` | Audit trail and integrity check |
| `POST /api/integrations/fhir/import` | Import a FHIR R4 Bundle |
| `POST /api/integrations/fhir/sync` | Pull one patient from the FHIR server (`{"mrn": ...}` or `{"fhir_patient_id": ...}`) |
| `GET /api/integrations/fhir/Patient/{id}/$everything` | Export a patient and their appointments as a FHIR Bundle |
| `POST /api/integrations/hl7` | Process one HL7 v2 message (`text/plain` or `{"message": ...}`); returns an ACK |
| `GET /api/evaluations/summary`, `GET /api/evaluations` | Quality scores per task type and stage |
| `POST /api/evaluations/run` | Re-score tasks (e.g. after changing prompts) |
| `GET /api/evaluations/dataset` | De-identified JSONL (question / answer / contexts / ground_truth) |

## Hugging Face models

All three models run locally on CPU, so no patient data leaves the machine. Each one falls back to the non-ML path,
with a logged warning, if it can't be loaded. `/api/health` reports what's actually active.

| Component | Model | What it does |
|---|---|---|
| RAG embeddings | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Semantic retrieval: "Has the insurer approved the prior auth?" finds "pre-authorization is pending with the payer" with no shared words. Each chunk records its embedding model; switching models re-indexes automatically on startup (or run `python -m scripts.reindex_embeddings`). |
| PHI de-identification | [`obi/deid_roberta_i2b2`](https://huggingface.co/obi/deid_roberta_i2b2) | A third masking pass, after known identifiers and regexes. It catches free-text names, relatives, hospitals, cities and dates such as "Tuesday", and leaves clinical terms alone. |
| Quality judge | [`cross-encoder/nli-deberta-v3-xsmall`](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) | Scores faithfulness and context metrics by entailment, so it rejects claims that contradict the context even when they reuse its wording. |

An optional fourth piece is `LLM_PROVIDER=huggingface`. It calls `huggingface_hub.InferenceClient` with a JSON-schema
`response_format` (grammar-constrained decoding). Point `HF_BASE_URL` at a self-hosted
[Text Generation Inference](https://huggingface.co/docs/text-generation-inference) server to keep generation in
your network. Prompts are always de-identified first.

## Database migrations (Alembic)

The schema is managed by Alembic (`migrations/`). The app runs `upgrade head` on startup (`AUTO_MIGRATE=true`).
A database created before migrations existed is detected, stamped at the baseline `0001`, and upgraded, so no data
is lost.

```bash
alembic upgrade head                               # apply migrations (uses DATABASE_URL)
alembic downgrade -1                               # roll back one revision
alembic revision --autogenerate -m "add x"         # after changing app/models.py; review the file before committing
```

Encrypted columns are autogenerated as `Text`, their storage type. With `AUTO_MIGRATE=false`, run migrations as a
deploy step instead. `tests/test_migrations.py` checks that `upgrade head` matches the ORM models exactly, that
migrations are reversible, and that the legacy upgrade path works.

## FHIR R4 and HL7 v2 connector

Every inbound record goes through the same department scoping, PHI masking and audit as the REST API. A coordinator
account can only create or update records in its own department. Imports are idempotent: patients are keyed by MRN,
and appointments and documents by source plus external id.

**FHIR** (`app/integrations/fhir.py`):

| FHIR resource | Maps to |
|---|---|
| `Patient` | Patient (MRN, name, DOB, phone, email, address; `managingOrganization.display` → department) |
| `Coverage` | Insurance provider and member id |
| `Appointment` | Appointment. `basedOn` → `ServiceRequest`s give the required labs (category *laboratory*) and referral (category *referral*; received once `active`/`completed`) |
| `DiagnosticReport` (final/amended/corrected) | Marks the ordered lab complete |
| `DocumentReference` | Document (inline base64 or fetched `Binary`), then PHI-masked and indexed for RAG |

Pre-authorization and required forms aren't core FHIR Appointment elements, so they're read from two extensions:
`http://clinops.local/fhir/StructureDefinition/preauth-status` (`valueCode`) and `.../required-form` (`valueString`).
`FHIRClient` handles bearer auth and search paging. `/fhir/Patient/{id}/$everything` exports in the same shape, so
the export round-trips.

**HL7 v2** (`app/integrations/hl7.py`) returns an `AA`, `AE` or `AR` ACK for every message:

| Message | Effect |
|---|---|
| `ADT^A01/A04/A05/A08/A28/A31` | Register or update the patient (PID, PV1-3 → department, IN1-4/IN1-36 → insurance) |
| `SIU^S12/S13/S14` | Book, reschedule or modify an appointment (SCH, AIS-3/AIS-4, AIL-3) |
| `SIU^S15` / `S26` | Cancel / no-show |
| `ORU^R01` | A final OBR result (OBR-25 = F/C) marks the lab complete |
| `MDM^T02…T10` | The TX OBX lines become a document, which is PHI-masked and indexed |

Pre-visit requirements travel in a site-specific segment:
`ZPA|<preauth status>|<lab~lab>|<form~form>|<referral required Y/N>|<referral received Y/N>`.
Interface engines connect over MLLP with `python -m scripts.mllp_listener --port 2575 --user <service account>`
(also a `mllp` service in docker-compose). Sample messages are in `samples/hl7/` and a sample bundle in `samples/`.

## Quality scoring (RAGAS metrics)

Every AI draft is scored at generation. It's scored again after approval, using the **human-approved output as
ground truth**, which is the point of the HITL feedback loop. Scores appear on each task in the review queue and,
aggregated, under **Quality & feedback**.

| Metric | Meaning |
|---|---|
| Faithfulness | Share of the answer's claims supported by what the model was given (catches hallucination) |
| Answer relevancy | Share of the answer's claims that address the task |
| Context precision | Rank-weighted precision of retrieved chunks (retrieval quality) |
| Context recall* | Share of the approved answer's claims supported by the retrieved context |
| Answer correctness* | 0.75 × claim-level F1 against the approved answer + 0.25 × semantic similarity |

\* Available only after approval.

The metric definitions follow RAGAS. The `ragas` package itself isn't a dependency: it pulls in LangChain and uses an
external judge model by default. Three judges are built in instead (`EVAL_MODE`):
- **`nli`** (default): the Hugging Face NLI cross-encoder decides whether the context entails each claim. It runs
  locally.
- **`heuristic`**: offline and deterministic, using lexical claim support. It's the fallback when the NLI model is
  unavailable, and it's good for regression checks.
- **`llm`**: the configured `LLM_PROVIDER` gives per-claim and per-chunk verdicts, which is RAGAS' own method. With
  Ollama or a self-hosted TGI server, no data leaves your network. If the judge fails, scoring falls back to the
  heuristic judge.

Answer relevancy uses a lexical keyword proxy for both `nli` and `heuristic`, so treat it as coarse.

All scoring runs on de-identified text. To use the actual `ragas` library, export the dataset
(`/api/evaluations/dataset`, or the button in the UI). It's JSONL with `question`, `answer`, `contexts` and
`ground_truth`, the column layout ragas expects.

## Production gaps (deliberately out of scope)
- **Vector store:** `LocalVectorStore` keeps embeddings in the relational DB and scans them in Python, which is
  fine for thousands of chunks. For scale, swap in pgvector or Qdrant; both only need `add` and `search`.
- **Queue:** tasks use FastAPI `BackgroundTasks`. Replace `workflows.dispatch` with Celery or RQ to scale out.
- **PHI detection:** the regex and NER passes reduce risk but aren't a certified de-identification method. Validate
  recall on your own documents before relying on them, and keep external LLM vendors under a BAA.
- **Integrations:** the FHIR connector pulls on demand; FHIR Subscriptions (push) and SMART Backend Services auth
  are next. HL7 coverage is limited to the message types listed above.
- **SSO/OIDC and audit log rotation/archival** are the natural next steps.
- This is a reference implementation. A HIPAA deployment also needs a BAA with any external LLM vendor,
  infrastructure hardening, and a compliance review.
