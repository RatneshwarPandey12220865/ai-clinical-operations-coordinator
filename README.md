<div align="center">

# 🏥 AI Clinical Operations Coordinator

### A non-diagnostic AI assistant for hospital admin work that never sends patient identifiers to an LLM and never acts without a human sign-off

**PHI de-identification · RBAC with department scoping · human-in-the-loop review · hash-chained audit trail · FHIR R4 + HL7 v2 · RAGAS-style quality scoring**

[![CI](https://github.com/RatneshwarPandey12220865/ai-clinical-operations-coordinator/actions/workflows/ci.yml/badge.svg)](https://github.com/RatneshwarPandey12220865/ai-clinical-operations-coordinator/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy_2-Alembic-D71F00)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-3_local_models-FFD21E?logo=huggingface&logoColor=black)
![LLM](https://img.shields.io/badge/LLM-Claude_%7C_Ollama_%7C_HF_TGI_%7C_mock-8A2BE2)
![FHIR](https://img.shields.io/badge/FHIR_R4-HL7_v2-E34F26)
![Tests](https://img.shields.io/badge/tests-74_offline-2EA44F)

[Highlights](#-highlights) · [Quick start](#-quick-start) · [Architecture](#-architecture) · [Security model](#-security-model) · [Reference](#-reference)

</div>

---

> **The problem.** Care coordinators lose hours chasing missing pre-auths, labs and referrals, and summarising documents. LLMs can help, but a hospital can't paste patient records into a chatbot, and it can't let a model write anything into a chart unreviewed.
>
> **The approach.** Mask identifiers *before* any model sees the text, block the call if anything slips through, keep every AI output in a review queue until a clinician approves it, and record every access in a tamper-evident log. The assistant summarises and flags gaps; it never diagnoses.

## ✨ Highlights

| | |
|---|---|
| 🛡️ **PHI never reaches the LLM** | Three masking passes (the patient's own identifiers, Safe Harbor regexes, then a clinical de-identification NER model). A **leak detector blocks the call** if a direct identifier survives. |
| 👩‍⚕️ **Human-in-the-loop by design** | Every draft waits in `PENDING_REVIEW`. **Separation of duties**: the person who asked can't approve. Edits are re-validated, re-masked and scored against the AI draft. |
| 🔐 **RBAC + department scoping** | Four roles, permission checks on every route, and out-of-department records return `404` so their existence doesn't leak. |
| 🔗 **Tamper-evident audit** | Logins, views, PHI reveals, AI runs and decisions go into a SHA-256 hash chain; `GET /api/audit/verify` finds edited, deleted or reordered rows. |
| 🚫 **Login lockout** | After 5 failed sign-ins a username gets `429` + `Retry-After` for 15 minutes, even with the right password. Lockouts are audited (HIPAA log-in monitoring). |
| 🤗 **Local Hugging Face models** | Embeddings, de-identification NER and an NLI quality judge all run on CPU, so no patient data leaves the machine. Each falls back gracefully if unavailable. |
| 🔌 **Speaks hospital** | FHIR R4 import/sync/export and HL7 v2 (ADT, SIU, ORU, MDM) over REST or MLLP, with the same scoping, masking and audit as the API. |
| 📊 **Measured quality** | RAGAS-style faithfulness, relevancy, context precision/recall and correctness, re-scored against the human-approved answer. |
| 🧪 **Runs with no API key** | A deterministic `mock` LLM means the whole system and 74 tests run offline. |

## 🚀 Quick start

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8765
```

Open **http://localhost:8765**. Demo data is seeded on first start; every account's password is `Password123!`.

| User | Role | Scope |
|---|---|---|
| `coord.rivera` / `coord.nguyen` | Coordinator | Cardiology / Oncology |
| `dr.patel` / `dr.okafor` | Clinician (can approve) | Cardiology / Oncology |
| `auditor` | Compliance auditor | All departments, masked data only |
| `admin` | Administrator | Everything |

The first start downloads three Hugging Face models (~0.9 GB); run `python -m scripts.download_models` to fetch them ahead of time. API docs at `/docs`, health and active models at `/api/health`, reset with `python -m scripts.reset_demo`.

<details open>
<summary><b>🎬 5-minute demo script</b></summary>

1. Sign in as **`coord.rivera`** → **Bottlenecks** → *Scan & queue* (or open a patient and run an AI task).
2. Sign out, sign in as **`dr.patel`** → **Review queue** → approve, edit or reject; note the quality scores on the task.
3. Open **Quality & feedback** to see acceptance and edit rates per task type.
4. Sign in as **`auditor`** → **Audit trail**: everything above is there, with identifiers masked, and the chain verifies.
5. Integrations: as `coord.rivera` → **Integrations** → process a sample HL7 message, or paste `samples/fhir_bundle_cardiology.json`.

</details>

## 📐 Architecture

```mermaid
flowchart TB
    UI["Browser portal<br/>(app/static)"] -->|JWT| API["FastAPI<br/>RBAC dependency on every route"]
    EHR["EHR / interface engine"] -->|FHIR R4 · HL7 v2 · MLLP| API

    API --> AUTH["Authorization & audit<br/>rbac.py · audit.py (hash chain)<br/>crypto.py (field encryption)<br/>login_guard.py"]
    API --> DATA["Data & RAG<br/>rag/parser.py · phi.py<br/>rag/store.py (scoped retrieval)"]
    API --> AI["AI workflows<br/>rules.py · llm/orchestrator.py<br/>llm/providers.py"]

    DATA --> DB[("PostgreSQL / SQLite")]
    AI --> PHI{"De-identify +<br/>leak check"}
    PHI -- clean --> LLM["Claude · Ollama · HF TGI · mock"]
    PHI -- identifier found --> BLOCK["Call blocked"]
    LLM --> GUARD["Guardrails<br/>diagnostic language, invented placeholders"]
    GUARD --> HITL["Review queue<br/>QUEUED → RUNNING → PENDING_REVIEW → APPROVED / REJECTED"]
    HITL --> EVAL["Quality scoring<br/>NLI judge · RAGAS metrics"]
```

<details>
<summary><b>🔍 How one AI request flows</b></summary>

1. **AuthN/AuthZ:** the JWT identifies the user, `require(Permission.X)` checks the role and `get_authorized_patient` checks department scope. Out-of-scope records return 404; denied attempts are audited.
2. **Context:** the rules engine computes findings, and retrieval is **pre-filtered by department and patient** before the similarity search runs.
3. **De-identification:** the patient's identifiers (name, MRN, DOB, phone, email, address, member ID) and regex-detected Safe Harbor classes become tokens such as `[PATIENT_NAME]` or `[PHONE_D3_1]`; the NER model catches free-text names, relatives, places and dates. A **leak detector blocks the LLM call** if any direct identifier survives.
4. **Generation:** the prompt requires schema-conformant JSON (a forced tool call for Claude, a JSON-schema `format` for Ollama, grammar-constrained decoding for TGI). Invalid output is retried with the validation error.
5. **Guardrails:** outputs are scanned for diagnostic or treatment language and invented placeholders. Flags are shown to the reviewer, not silently fixed.
6. **HITL:** reviewers with `phi:view` see identifiers re-inserted; auditors see the masked version. A requester can't approve their own task. Edits are validated, re-masked and scored for similarity to the draft.
7. **Audit:** every step is appended to the SHA-256 chain.

</details>

## 🔐 Security model

| Permission | admin | clinician | coordinator | auditor |
|---|:-:|:-:|:-:|:-:|
| read patients / view PHI | ✓ | ✓ | ✓ | |
| edit patients & appointments | ✓ | | ✓ | |
| upload documents, run AI tasks | ✓ | ✓ | ✓ | |
| **approve / reject AI output** | ✓ | ✓ | | |
| review queue & metrics (read) | ✓ | ✓ | queue only | ✓ (masked) |
| audit log, manage users | ✓ | | | audit only |

Plus: field-level encryption for identifiers (with blind indexes for lookup), login lockout with `Retry-After`, separation of duties, and masked-by-default document views (`?reveal=true` is permission-checked and audited).

## ✅ Tests

```bash
python -m pytest          # 74 fast offline tests: mock LLM, hashing embeddings, heuristic judge
python -m pytest -m hf    # opt-in: loads the real Hugging Face models
```

Covered: PHI masking and leak blocking, RBAC and department scoping, separation of duties, the audit chain, login lockout, the HITL workflow, FHIR/HL7 mapping and ACKs, evaluation metrics, and Alembic migrations (schema matches the models, reversible, legacy upgrade path). GitHub Actions runs the offline suite on every push.

## 📚 Reference

<details>
<summary><b>⚙️ Configuration (<code>.env</code>, see <code>.env.example</code>)</b></summary>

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
| `EVAL_MODE` | `nli` | `heuristic` (offline, lexical) or `llm` (uses `LLM_PROVIDER` as the RAGAS judge) |
| `LOGIN_MAX_FAILURES` / `LOGIN_WINDOW_SECONDS` | `5` / `900` | Lock a username after this many failed sign-ins; `0` disables |
| `ALLOW_SELF_APPROVAL` | `false` | Separation-of-duties switch |

The `mock` provider is deterministic and offline, so the whole system runs and the tests pass with no API key.

#### Docker (PostgreSQL + optional local LLM)
```bash
cp .env.example .env
docker compose up --build                       # API + Postgres
docker compose --profile local-llm up -d        # + Ollama; then: docker compose exec ollama ollama pull llama3.1
```

</details>

<details>
<summary><b>📡 Endpoints</b></summary>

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

</details>

<details>
<summary><b>🤗 Hugging Face models</b></summary>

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

</details>

<details>
<summary><b>🗄️ Database migrations (Alembic)</b></summary>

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

</details>

<details>
<summary><b>🔌 FHIR R4 and HL7 v2 connector</b></summary>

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

</details>

<details>
<summary><b>📊 Quality scoring (RAGAS metrics)</b></summary>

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

</details>

## 🚧 Production gaps (deliberately out of scope)
- **Vector store:** `LocalVectorStore` keeps embeddings in the relational DB and scans them in Python, which is
  fine for thousands of chunks. For scale, swap in pgvector or Qdrant; both only need `add` and `search`.
- **Queue:** tasks use FastAPI `BackgroundTasks`. Replace `workflows.dispatch` with Celery or RQ to scale out.
- **PHI detection:** the regex and NER passes reduce risk but aren't a certified de-identification method. Validate
  recall on your own documents before relying on them, and keep external LLM vendors under a BAA.
- **Integrations:** the FHIR connector pulls on demand; FHIR Subscriptions (push) and SMART Backend Services auth
  are next. HL7 coverage is limited to the message types listed above.
- **Login lockout state** lives in the API process. With several replicas, move it to Redis or the database.
- **SSO/OIDC and audit log rotation/archival** are the natural next steps.
- This is a reference implementation. A HIPAA deployment also needs a BAA with any external LLM vendor,
  infrastructure hardening, and a compliance review.

---

<div align="center">

Built by **[Ratneshwar Pandey](https://github.com/RatneshwarPandey12220865)** · [Portfolio](https://ratneshwarpandey12220865.github.io/) · [LinkedIn](https://www.linkedin.com/in/ratneshwar-pandey-a91bb5244)

<sub>A reference implementation, not a certified medical device or de-identification method. See the production gaps above.</sub>

</div>
