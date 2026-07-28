# MedCoPilot

Clinical documentation service (Container 3): converts a doctor–patient dialogue
into structured **SOAP** notes (Subjective / Objective / Assessment / Plan) with
ICD coding and per-note confidence.

The baseline is built task-by-task for traceability. Scope, requirements and the
task breakdown live in GitHub issues — start from user story **#7 (SOAP extraction,
baseline)**.

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

## Development

Install the toolchain and the project's dev dependencies (ruff, mypy, pytest):

```bash
make install          # uv sync
```

Enable the git pre-commit hooks (ruff lint + format, mypy, whitespace/EOF/YAML):

```bash
uv run pre-commit install
```

Run the full quality gate — the same checks CI runs on every push and pull
request:

```bash
make check            # ruff check + mypy + pytest
```

Individual targets are also available: `make lint`, `make format`,
`make typecheck`, `make test`. The optional Streamlit dependency and its AppTest
suite stay isolated behind `make demo-test`.

### Integration tests are opt-in

`make check` runs hermetically, so the suite **skips** every test that needs a
real service — around twenty of them, covering repository round-trips through
PostgreSQL, the durable-publication outbox, and the live HAPI FHIR contract. A
clean `make check` therefore does not on its own mean the integration tests
passed. Run `pytest -rs` to see exactly what was skipped and why.

CI provisions PostgreSQL and sets `DATABASE_URL`, so the database integration
tests do run on every push; only the two HAPI contract tests stay opt-in. To run
everything locally, point the suite at a scratch database and the seeded mock
EHR (`make mock-ehr-up && make mock-ehr-seed` first):

```bash
DATABASE_URL=postgresql+asyncpg://medcopilot:medcopilot@localhost:5432/medcopilot \
MOCK_EHR_BASE_URL=http://localhost:8080/fhir \
FHIR_LIVE_TEST=1 FHIR_BASE_URL=http://localhost:8080/fhir \
    uv run pytest -q -rs
```

Use a throwaway database: these tests run migrations and write rows.

## Demo UI

`ui/app.py` is a small [Streamlit](https://streamlit.io/) app for exercising the
service by hand. Its doctor-facing navigation follows the clinical task —
**1 · Create note**, **2 · Review & sign**, and **3 · Patient records** — with
an individual-note viewer under **FHIR SOAP notes** and configuration and raw
payloads isolated under **Support**. It is a **demo only** (out of scope for
every DoD): a thin HTTP client over the REST API and local HAPI FHIR, kept in
its own optional `demo` dependency group so the core install and the production
image stay lean. It imports nothing from `src`;
`tests/test_streamlit_ui.py` covers its lifecycle, publication controls,
read-only FHIR browser, and separation of user-facing and diagnostic content
through Streamlit AppTest.

The **Create note** tab accepts a visit conversation, optionally links a patient
for safety context, and produces a draft clinical note. The result shows the
four S/O/A/P sections, ICD-10 coding, a percentage AI-confidence score, and the
conversation evidence for each clinical statement. A supplied Patient
reference, FHIR resource id, or patient identifier also loads read-only history
from local HAPI: allergies, diagnoses, medications, observations, and matching
previous document Bundles. If no patient is supplied or FHIR has no matching
history, the panel displays `no info on this patient`.

The API keeps the bundled JSON context source by default. Set
`EHR_CONTEXT_SOURCE=fhir` when running the local demo so the same selected FHIR
patient grounds extraction and editor prompts. The inbound adapter is read-only,
labels every fact with its FHIR resource reference, bounds the context with
`EHR_CONTEXT_MAX_CHARS`, and discards document Bundles whose Composition belongs
to another patient.

**The baseline API must be running first** (see `make run`, and bring up the
database and model server per the sections below):

```bash
uv run --group demo streamlit run ui/app.py
```

The `--group demo` flag installs Streamlit on first use. Point the app at a
non-default API with the field in **Support** or the `MEDCOPILOT_API_URL`
environment variable (default `http://localhost:8000`).

The **Patient records** tab is read-only and sends only `GET` requests. Start and
seed the synthetic local HAPI service with `make mock-ehr-up` and
`make mock-ehr-seed`, then choose a plain-language record type or paste a
reference such as `Bundle/{id}`. Document Bundles are rendered as a clinical
summary with the embedded Composition, patient, SOAP sections, Conditions,
ICD codes, and source dialogue; the complete FHIR JSON is collected in
**Support**. Configure another local endpoint with the field in **Support** or
`MEDCOPILOT_FHIR_URL` (default `http://localhost:8080/fhir`). Do not point this
demo browser at a production EHR or use real patient data.

The separate **FHIR SOAP notes** tab expands every document Bundle into its
individual SOAP notes. Select **Load SOAP notes**, then choose a note from the
newest-first dropdown to see only that note's Subjective, Objective, Assessment,
and Plan sections, linked diagnosis coding, patient and document metadata, and
attached source conversation. This view is also read-only.

The **Support** tab keeps technical details out of the clinical workflow. It
contains the API and FHIR endpoint settings, the manual report-id fallback,
latest raw payload snapshots gathered while using the other tabs, and the most
recent request error. Clearing this diagnostic collection does not modify any
report, correction, publication, or FHIR resource.

### Demo: review and sign workflow

The **Review & sign** tab drives the whole doctor-correction lifecycle
(story #8) against the same API. It lists every report (`GET /reports`) newest
first using a visit-date label, and the report you just extracted is
pre-selected. Pick one and **Review selected note** to open or resume its draft
(`POST /reports/{id}/correction`); no report id is typed by hand (an ID-based
fallback is kept under **Support** for troubleshooting).
The selected report's **source conversation** is available in a collapsed
section in speaking order
(`GET /dialogues/{dialogue_id}`), so the reply text each citation points at sits
on screen next to the correction.

The screen presents those states as **Draft**, **Signed**, **Sending**, and
**Saved to the patient record**, with a progress indicator and clinician stamp.
The clinical content appears before quality metrics and publication details,
and each note shows its S/O/A/P sections, ICD coding, and source evidence.

While the correction is a draft you can, wired to the API:

- **edit a note manually** — replace its section text, pick which turns each claim cites,
  and re-code the ICD (`PUT …/notes/{note_id}`);
- **add another clinical note** (`POST …/notes`);
- **delete a note** (`DELETE …/notes/{note_id}`);
- **sign the note** under a clinician ID (`POST …/verify`).

Once signed the UI reflects the locked state and **Reopen note for editing**
(`POST …/reopen`) returns it to a draft until publication is requested. The
signed screen also offers **Send to patient record**, with the bundled synthetic
Patient, Encounter and Practitioner links prefilled in a collapsed detail
section. A pending delivery shows its attempt count, automatic retry and last
error; a delivered publication shows its saved time and keeps the document
reference and version under **Record details**. All API errors are rendered as
readable messages.

| Correction state | Edit/editor/verify | Reopen | Quality | Publication UI |
|---|---:|---:|---:|---|
| `draft` | Yes | No | No | None |
| `verified` | No | Yes | Yes | Request form |
| `publication_pending` | No | No | Yes | Pending/retry status |
| `published` | No | No | Yes | Delivered Bundle details |

The **Review summary** loads `GET /dialogues/{dialogue_id}/quality` after signing
and shows added notes, removed notes, text edits, and diagnosis edits. Product
metrics for AI suggestions remain available in the collapsed **AI suggestion
history** section. Raw quality and metric responses are collected under
**Support**.

This tab relies on the read endpoint **`GET /dialogues/{id}`** — it returns a
dialogue with its ordered turns (`{id, speaker, text}`), or `404` if the
dialogue does not exist — so the UI can turn each citation's opaque `turn_id`
back into the text the doctor actually said. Unlike the demo UI, that endpoint
is real API surface and is unit-tested.

### Demo: LLM correction editor (story #12)

The same **Review & sign** tab carries **Edit with AI assistance** — a
demonstration of story #12, driven entirely through the REST API (the UI never
calls the model directly). On a draft correction, type a request and **Suggest
changes** (`POST …/editor/proposals`): the agent drafts an edit as a set of
`add_note` / `update_note` / `delete_note` operations, persisted as *pending*,
applying nothing yet. Each operation shows its type and target Note, a **before /
proposed** diff with the cited turns and the effective ICD state acceptance
will produce. The agent cannot author ICD coding: an unchanged diagnosis keeps
its code, while a changed diagnosis is shown uncoded for doctor review.

Every operation is decided on its own with **Apply this change** / **Keep current note**
(`POST …/operations/{id}/accept|reject`). Pending operations sit in their own
prominent section — *what still needs a decision* — separate from the decided
ones, and the proposal's overall status (**pending / accepted / rejected /
mixed**) is shown above them. Accepting an operation applies it and the
correction refreshes to show the change; rejecting one leaves the correction
untouched. **Sign note is disabled while any operation is pending** (the API also
rejects it with `409 pending_operations_block_verify`, shown readably). The
acceptance metric of the session is available in **AI suggestion history**.

The `soap-edit/v6` prompt and validator distinguish adding content from adding
a new note. If a small model labels an unambiguous existing-note edit as
`add_note`, the validator retargets it to that note and preserves every omitted
section. An explicit request to add, append or include content in a section
merges unique new claims with that section; replace/rewrite remains full
replacement, and an empty list clears only an explicitly cleared section. A
real `add_note` remains available when the request explicitly asks for a
distinct new or separate note. Likewise, `delete_note` is accepted only when
the request explicitly deletes an entire note. A destructive response to a
phrase, claim, sentence, or SOAP-section edit is rejected and regenerated as
an in-place `update_note`. Current claims expose their source dialogue turn to
the model, citation indexes are constrained to the actual `1..N` dialogue
range, and an out-of-range citation retry includes that range and asks the model
to reuse the current claim's source for wording-only edits.

Like the rest of this tab, the editor is **demo only** and out of scope for
every DoD — a thin HTTP client over endpoints that are themselves unit-tested.

## SOAP correction workflow (story #8)

The generated report is the model's output and is **immutable**: `GET
/reports/{id}` always returns that original, before and after any correction. A
doctor's edits live in a separate, single working version — the *correction* —
which starts as a `draft` and becomes `verified` once the doctor has checked it.
Accepting it for EHR publication moves it permanently through
`publication_pending` to `published`.
Every corrected note keeps a `source_note_id` back to the original note it was
copied from (a doctor-added note has `source_note_id: null`).

The correction is keyed by the report it edits — at most one per report — so all
endpoints hang off `/reports/{report_id}/correction`:

| Method + path | Purpose |
|---|---|
| `POST /reports/{report_id}/correction` | Open the draft, or return the existing one (idempotent). |
| `GET /reports/{report_id}/correction` | Return the current draft/verified version. |
| `PUT /reports/{report_id}/correction/notes/{note_id}` | Replace a note's S/O/A/P sections, citations and ICD. |
| `POST /reports/{report_id}/correction/notes` | Add a doctor-authored note. |
| `DELETE /reports/{report_id}/correction/notes/{note_id}` | Delete a note. |
| `POST /reports/{report_id}/correction/verify` | Verify the draft (`draft → verified`). |
| `POST /reports/{report_id}/correction/reopen` | Return a verified correction to editing (`verified → draft`). |

Editing is only allowed while the correction is a `draft`; a `verified`
correction rejects every change until it is reopened. Once publication is
requested, both `publication_pending` and `published` reject edit, reopen and
repeat verification operations.

### Request examples

Open (or resume) the correction:

```bash
curl -X POST http://localhost:8000/reports/$REPORT_ID/correction
```

Replace a note's content. Sections mirror the response shape; each claim must
cite at least one turn of the **source dialogue** (an ungrounded citation is
rejected), and only Assessment claims carry an `icd`:

```bash
curl -X PUT http://localhost:8000/reports/$REPORT_ID/correction/notes/$NOTE_ID \
  -H 'Content-Type: application/json' \
  -d '{
        "assessment": [
          {
            "text": "Migraine without aura.",
            "citations": [{"turn_id": "'$TURN_ID'", "quote": "headache for three days"}],
            "icd": {"code": "G43.0", "name": "Migraine without aura",
                    "classifier_url": "https://icd/G43.0"}
          }
        ],
        "plan": [
          {"text": "Start sumatriptan.", "citations": [{"turn_id": "'$TURN_ID'"}]}
        ]
      }'
```

Add a note (same body shape, no `note_id`), delete a note, then verify and, if
needed, reopen:

```bash
curl -X POST   http://localhost:8000/reports/$REPORT_ID/correction/notes -H 'Content-Type: application/json' -d '{ ... }'
curl -X DELETE http://localhost:8000/reports/$REPORT_ID/correction/notes/$NOTE_ID
curl -X POST   http://localhost:8000/reports/$REPORT_ID/correction/verify -H 'Content-Type: application/json' -d '{"doctor_id": "dr-house"}'
curl -X POST   http://localhost:8000/reports/$REPORT_ID/correction/reopen
```

> **`doctor_id` is not authentication.** It is only an attribution label stamped
> onto the verified version (recorded as `verified_by`) so the corrected note
> shows who signed off. It grants no access, is not verified against any
> identity provider, and must not be treated as a security or authorization
> mechanism. Real authn/authz is out of scope for this baseline.

### Errors

Correction errors return a stable body `{"code": "...", "detail": "..."}` with a
machine-readable `code`:

| Status | `code` | Cause |
|---|---|---|
| 404 | `report_not_found` | The report to correct does not exist. |
| 404 | `correction_not_found` | The report has no correction yet. |
| 404 | `note_not_found` | The note id does not belong to the correction. |
| 409 | `correction_not_editable` | Editing a `verified` correction (reopen it first). |
| 409 | `invalid_correction_transition` | Reopening or verifying a publication-locked correction. |
| 422 | `citation_not_in_source_dialogue` | A claim cites a turn absent from the source dialogue. |
| 422 | `empty_doctor_id` | `verify` was called without a non-blank `doctor_id`. |
| 422 | `duplicate_source_note` | Two corrected notes claim the same source note. |

## LLM SOAP editor (story #12)

A doctor can ask an LLM to amend the correction. The model never edits the
correction directly: a request becomes a **proposal** — an ordered list of note
operations (`add_note` / `update_note` / `delete_note`), each decided on its own.
Nothing is applied until the doctor accepts an operation; an accepted operation
is applied **through the same #8 correction domain** (so `revision` bumps exactly
as a manual edit would) while a rejected one leaves the correction untouched. The
full trace — every proposal, operation, decision, before-snapshot and proposed
content, with model/prompt version and timestamps — is persisted as the durable
log that both this online metric and the future offline miner read.

| Method + path | Purpose |
|---|---|
| `POST /reports/{id}/correction/editor/proposals` | Draft a proposal from `{user_request, patient_id}`; persist PENDING ops, apply nothing. |
| `GET /reports/{id}/correction/editor/proposals` | Return the active proposal (else the most recent), each op with its before/proposed diff and decision. |
| `POST …/proposals/{proposal_id}/operations/{operation_id}/accept` | Accept one op and apply it to the correction. |
| `POST …/proposals/{proposal_id}/operations/{operation_id}/reject` | Reject one op; the correction is unchanged. |
| `GET /reports/{id}/correction/editor/metric` | Operation-level acceptance metric (optional `since`/`until`). |

Rules enforced across the flow:

- **ICD never travels through a proposal.** An accepted `update_note` materializes
  the patched S/O/A/P content while preserving existing ICD codings only when
  the diagnosis text is unchanged — an LLM can neither set nor clear an ICD.
- **Updates are section patches.** An omitted or `null` section is preserved,
  an explicit empty list clears it, and a supplied list replaces it. This keeps
  unrelated clinical content such as allergies even if a small model returns
  only the section it was asked to change.
- **Pending operations block `verify`** (`409 pending_operations_block_verify`).
- **One active proposal at a time:** a new proposal is refused until every
  operation of the current one is decided (`409 active_proposal_exists`).
- **Decisions are idempotent;** the opposite verdict on a decided op conflicts
  (`409 conflicting_decision`).
- **A doctor's manual edit** (`PUT/POST/DELETE …/correction/notes…`) auto-rejects
  the active proposal's still-pending operations with reason `doctor_edit`. This
  is a recorded side effect that stays in the durable log and counts toward the
  metric; `verify`/`reopen` do not auto-reject.

### Request examples

```bash
# 1. draft a proposal (nothing is applied yet)
curl -X POST http://localhost:8000/reports/$REPORT_ID/correction/editor/proposals \
  -H 'Content-Type: application/json' \
  -d '{"user_request": "Tighten the assessment and drop the fatigue note.", "patient_id": "P001"}'

# 2. review the operations with their before/proposed diff
curl http://localhost:8000/reports/$REPORT_ID/correction/editor/proposals

# 3. accept one operation, reject another (mixed)
curl -X POST http://localhost:8000/reports/$REPORT_ID/correction/editor/proposals/$PID/operations/$OP_A/accept
curl -X POST http://localhost:8000/reports/$REPORT_ID/correction/editor/proposals/$PID/operations/$OP_B/reject

# 4. read the acceptance metric (optionally windowed by proposal-creation time)
curl "http://localhost:8000/reports/$REPORT_ID/correction/editor/metric?since=2026-07-01T00:00:00Z"
```

### Acceptance metric semantics

Computed at the **operation** level (never proposal level) from the durable log:

| Field | Meaning |
|---|---|
| `proposed` / `accepted` / `rejected` / `pending` | Operation counts in range. |
| `acceptance_rate` | `accepted / (accepted + rejected)` — decided ops only; **`null`** when there are no decisions yet. |
| `breakdown` | The same counts sliced by `(model_id, prompt_version)`. |
| `since` / `until` | The applied time window (filters by each proposal's creation time). |

Auto-rejects from doctor edits count as `rejected`, so the rate reflects how often
the LLM's still-pending suggestions were superseded by hand.

### Errors

Editor errors use the same stable `{"code": "...", "detail": "..."}` body:

| Status | `code` | Cause |
|---|---|---|
| 404 | `correction_not_found` | The report has no correction to edit. |
| 404 | `proposal_not_found` | No editor session/proposal for the correction. |
| 404 | `operation_not_found` | The operation id is not in the proposal. |
| 409 | `active_proposal_exists` | A proposal with pending operations already exists. |
| 409 | `correction_not_proposable` | The correction is verified (reopen it first). |
| 409 | `stale_operation_target` | The target note changed since the proposal was formed. |
| 409 | `conflicting_decision` | A decided operation was flipped to the opposite verdict. |
| 409 | `pending_operations_block_verify` | `verify` while an operation is still undecided. |
| 422 | `invalid_generated_content` | The model's proposal failed validation. |

## Online SOAP quality (story #10)

`GET /dialogues/{dialogue_id}/quality` calculates extraction quality against the
dialogue's current **verified** doctor correction. Metrics are calculated on
every request and are not persisted: the immutable generated `SoapReport` and
the latest saved correction remain the sources of truth.

| Response field | Meaning |
|---|---|
| `dialogue_id` | Dialogue whose extracted report is being evaluated. |
| `report_id` | Immutable generated report used as the comparison source. |
| `correction_id` | Doctor correction used as the verified target. |
| `notes_added` | Doctor-authored notes (`source_note_id: null`). |
| `notes_removed` | Original notes with no corrected note carrying their id. |
| `changed_characters` | Sum of character edit distances across matched notes only. |
| `diagnosis_changes` | Matched notes whose Assessment text or ICD tuple changed. |
| `note_diffs` | Per-matched-note ids, character distance and diagnosis-change flag. |

Corrected and original notes are matched only by `source_note_id`; text
similarity is never used for lineage. For each matched note, claim text is
concatenated in stable Subjective → Objective → Assessment → Plan order and a
unit-cost Levenshtein distance is calculated (insertion, deletion and
substitution each cost 1). Only newline forms are normalized. IDs, citations,
confidence and ICD metadata do not contribute to `changed_characters`.
Added/removed notes are counted separately and do not inflate character or
diagnosis metrics. An ICD-only change still increments `diagnosis_changes`.

The endpoint is intentionally unavailable while the correction is a draft. A
reopen immediately hides previously available metrics; the next verification
exposes a fresh calculation over the updated content.

```bash
curl http://localhost:8000/dialogues/$DIALOGUE_ID/quality
```

Quality errors use the same stable `{"code": "...", "detail": "..."}` body:

| Status | `code` | Cause |
|---|---|---|
| 404 | `report_not_found` | No extracted report exists for the dialogue. |
| 404 | `correction_not_found` | The report has no doctor correction. |
| 409 | `REPORT_NOT_VERIFIED` | The correction is still a draft or was reopened. |

Quality remains available while the verified correction is
`publication_pending` and after it becomes `published`; those states retain the
same immutable doctor-verified content.

## FHIR/EHR publication (story #9)

Only a verified correction can be accepted for publication. Acceptance is a
single database transaction that creates an immutable, SHA-256-addressed
snapshot of the full dialogue and correction, moves the correction to
`publication_pending`, and stores a durable outbox event containing the same
snapshot. At most one publication and one outbox event exist per correction.

```text
draft → verified → publication_pending → published
```

The last two states are permanently locked. A failed or disabled EHR does not
reopen the report and does not discard the payload; it remains pending for a
later attempt.

| Method + path | Purpose |
|---|---|
| `POST /reports/{report_id}/publication` | Accept a verified correction; pending responses use HTTP 202. Repeats return the existing publication. |
| `GET /reports/{report_id}/publication` | Read status, attempts, next retry, last error and remote Bundle identity. |

Request body:

```json
{
  "patient_ref": "Patient/mock-patient-001",
  "encounter_ref": "Encounter/mock-encounter-001",
  "author_ref": "Practitioner/mock-practitioner-001"
}
```

The dispatcher selects committed due events with `FOR UPDATE SKIP LOCKED`, so
multiple replicas do not process the same row concurrently. Failures increment
the persisted attempt count and schedule exponential backoff without a terminal
discard state. On success, publication delivery, correction `published` state
and outbox acknowledgement are committed together. If HAPI creates the Bundle
but its response is lost, the next attempt finds it by the deterministic FHIR
identifier before attempting conditional create.

### FHIR R4 document mapping

The remote resource is `Bundle.type = document`; its first entry is a final
`Composition`. Patient, Encounter and Practitioner are loaded from the mock EHR
and embedded as snapshot resources. Every internal reference uses a stable
`urn:uuid` derived from the publication id.

- Each SOAP Note contains nested Subjective, Objective, Assessment and Plan
  sections in canonical order, including claim text and evidence citations.
- An Assessment with ICD produces an encounter-diagnosis `Condition` using
  `http://hl7.org/fhir/sid/icd-10`; uncoded assessments remain narrative only.
- The ordered dialogue, including turn ids, speakers and text, is an inline JSON
  attachment in `DocumentReference`.
- `Bundle.identifier` and `Composition.identifier` use
  `FHIR_IDENTIFIER_SYSTEM|publication_id`, making retry lookup and conditional
  create deterministic.

### Dispatcher configuration and recovery

The dispatcher is disabled by default so tests and extraction-only deployments
never contact an external service. Configure `.env` and restart the app:

```bash
FHIR_BASE_URL=http://localhost:8080/fhir
FHIR_DISPATCHER_ENABLED=true
```

`FHIR_DISPATCHER_POLL_SECONDS`, `FHIR_DISPATCHER_BATCH_SIZE`,
`FHIR_RETRY_INITIAL_SECONDS` and `FHIR_RETRY_MAX_SECONDS` control polling and
persisted backoff. To recover operationally, restore FHIR connectivity and
leave or re-enable the dispatcher; no database row needs to be recreated or
manually reset. `GET /reports/{id}/publication` exposes the last error and next
attempt.

Stable publication errors use the common `{"code": ..., "detail": ...}` body:

| Status | `code` | Cause |
|---|---|---|
| 404 | `correction_not_found` | The report has no correction to publish. |
| 404 | `publication_not_found` | No publication has been requested. |
| 409 | `report_not_verified` | The correction is still a draft. |
| 422 | `invalid_fhir_reference` | Patient, Encounter or Practitioner reference has an invalid type or id. |

### Local HAPI FHIR contract

The mock uses the pinned HAPI FHIR R4 image and synthetic patients, encounters,
history resources, a prior clinical document, and a practitioner fixture:

```bash
make mock-ehr-up
make mock-ehr-seed
make mock-ehr-live-test
make mock-ehr-down
```

The opt-in live test submits the document to HAPI validation and verifies that
two deliveries resolve to one Bundle. The development container uses volatile
storage, so run `make mock-ehr-seed` again after a container restart; pending
publications remain durable in PostgreSQL and resume automatically once those
synthetic references are available.

## Model serving (vLLM + GPU)

The clinical reasoning stages (SOAP extraction, NLI groundedness scoring) call
**MedGemma 4B** (`google/medgemma-4b-it`) through an OpenAI-compatible API served
by [vLLM](https://docs.vllm.ai/). It runs as the `vllm` compose service, guarded
by the `gpu` profile so the default stack (`app` + `postgres`) stays CPU-only.

**Requirements:**

- An NVIDIA GPU with compute capability **>= 8.0** (Ampere or newer, e.g. L4 /
  A100 / RTX 30-series). gemma3 runs in `bfloat16`; float16 is numerically
  unstable for it and older cards (T4, P100) cannot run bf16.
- The [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/)
  so Docker can pass the GPU into the container.
- ~8 GB of free VRAM for the weights plus headroom for the KV cache.
- MedGemma is **gated**: accept the licence at
  <https://huggingface.co/google/medgemma-4b-it>, then set `HF_TOKEN` in `.env`
  (see `.env.example`).

**Bring the model up:**

```bash
docker compose up vllm            # downloads the checkpoint on first run
curl http://localhost:8001/v1/models   # host port 8001 -> container 8000
```

The launch arguments live in `src/infra/vllm` (`VllmDeployment` /
`MEDGEMMA_4B`) as the reusable source of truth; the compose command mirrors
them. Within the compose network the app reaches the server at
`http://vllm:8000/v1` (`VLLM_BASE_URL`).

### Optional local debugging with LM Studio

vLLM and `google/medgemma-4b-it` remain the application defaults. For local
debugging, LM Studio can serve an already-loaded MedGemma through the same
OpenAI-compatible adapter, commonly at `http://127.0.0.1:1234/v1`. Read the
exact model id advertised by the local server, then preflight both model
discovery and JSON-schema completion:

```bash
curl http://127.0.0.1:1234/v1/models

VLLM_BASE_URL=http://127.0.0.1:1234/v1 \
MODEL_ID='<id returned by /v1/models>' \
    make model-preflight
```

Set `VLLM_API_KEY` only if the local server requires one; the adapter already
supplies its non-secret placeholder when the variable is unset. Start the host
API with the same `VLLM_BASE_URL` and `MODEL_ID`, plus
`NLI_CONFIDENCE_ENABLED=false`: LM Studio supports the schema-guided extraction
and editor calls, but does not currently return the token logprobs required by
the vLLM NLI confidence scorer. Removing those overrides returns to the vLLM
defaults, where confidence is enabled; no production compose setting changes.

## Manual acceptance (SOAP extractor smoke test)

`scripts/smoke_extractor.py` is a QA-runs-it-by-hand acceptance check — **not**
a pytest test and not part of `make check` or CI. It pushes a few varied
dialogues (pneumonia, hypertension, back pain) through the real extractor on a
live vLLM server, validates each `SoapReport` against the SOAP invariants
(S/O/A/P structure, at least one note per dialogue, every claim citing a real
dialogue turn), and prints a per-dialogue pass/fail report. It exits non-zero if
any dialogue fails.

With the model server up (see above), run it against the host endpoint:

```bash
VLLM_BASE_URL=http://localhost:8001/v1 MODEL_ID=google/medgemma-4b-it \
    PYTHONPATH=src uv run python scripts/smoke_extractor.py
```

Required environment variables:

- `VLLM_BASE_URL` — OpenAI-compatible base URL of the vLLM server (e.g.
  `http://localhost:8001/v1`).
- `MODEL_ID` — served model id (e.g. `google/medgemma-4b-it`).
- `PYTHONPATH=src` — so the `src`-layout packages import.

## Manual acceptance (SOAP edit agent smoke test)

`scripts/smoke_editor.py` is the QA-runs-it-by-hand acceptance check for the LLM
SOAP edit agent (story #12) — **not** a pytest test and not part of `make check`
or CI (the unit suite in `tests/test_llm_editor.py` mocks the LLM). It builds a
doctor correction from a canned dialogue, asks the real agent on a live vLLM
server to satisfy a plain edit request (e.g. "add a follow-up plan note"), and
checks the returned `ProposalDraft` against the agent's contract: every operation
is add / update / delete, each update / delete targets a note that exists in the
correction, every proposed claim cites a real dialogue turn, and no ICD coding
can appear (the output schema has no channel for it). It prints a per-fixture
pass/fail report and exits non-zero if any fixture fails.

With the model server up (see above), run it against the host endpoint:

```bash
VLLM_BASE_URL=http://localhost:8001/v1 MODEL_ID=google/medgemma-4b-it \
    PYTHONPATH=src uv run python scripts/smoke_editor.py
```

The required environment variables are the same as for the extractor smoke test
above (`VLLM_BASE_URL`, `MODEL_ID`, `PYTHONPATH=src`).

## Demo / E2E

`scripts/e2e_smoke.py` is the end-to-end happy-path scenario `[#7/NFR-4]`: it
drives the whole stack over HTTP — `POST /dialogues`, `POST
/dialogues/{id}/report?patient_id=P001`, `GET /reports/{id}` — and asserts the
persisted `SoapReport` is a well-formed clinical document: at least one note,
all four S/O/A/P sections populated, a complete ICD coding on the Assessment, a
per-note groundedness `confidence` in `[0, 1]`, and every claim traced to a real
dialogue turn. It prints a readable pass/fail report and exits non-zero on
failure. Like the smoke tests, it is run by hand — not pytest, not CI.

`scripts/demo_workflow_smoke.py` is the complete synthetic workflow gate. It
creates a dialogue containing a penicillin allergy, runs real MedGemma
extraction, reads the persisted report, opens and edits the correction, reviews
an LLM proposal, verifies it, reads online quality, requests FHIR publication,
waits for durable delivery, and confirms the final correction is `published`
with a remote Bundle identity. It requires the API, PostgreSQL, MedGemma, the
enabled publication dispatcher, and seeded local HAPI:

```bash
BASE_URL=http://localhost:8000 \
PUBLICATION_TIMEOUT=120 \
    make workflow-smoke
```

The runner uses only the bundled synthetic references
`Patient/mock-patient-001`, `Encounter/mock-encounter-001`, and
`Practitioner/mock-practitioner-001`.

### Full stack, one command (GPU machine)

Brings up everything: `postgres` (healthcheck) → `app` (auto-applies Alembic
migrations on startup, then serves) plus `vllm` serving MedGemma (the `app`
waits for it to pass its healthcheck before serving). Needs an NVIDIA GPU, the
NVIDIA Container Toolkit, and `HF_TOKEN` in `.env` (see "Model serving" above):

```bash
docker compose --profile gpu up -d   # wait until `app` and `vllm` are healthy
BASE_URL=http://localhost:8000 PYTHONPATH=src uv run python scripts/e2e_smoke.py
```

### Pragmatic variant: a MedGemma is already running

When a vLLM MedGemma is already serving on the host (single GPU already busy),
skip the compose `vllm` and run the `app` on the host against a Postgres and
that existing endpoint. Bring up just the database, then the app:

```bash
docker compose up -d postgres        # or any scratch Postgres you can reach

DATABASE_URL=postgresql+asyncpg://medcopilot:medcopilot@localhost:5432/medcopilot \
VLLM_BASE_URL=http://localhost:8001/v1 MODEL_ID=google/medgemma-4b-it \
PYTHONPATH=src uv run uvicorn app.main:app --port 8000  # migrations auto-apply on startup

BASE_URL=http://localhost:8000 PYTHONPATH=src uv run python scripts/e2e_smoke.py
```

The NLI groundedness scorer is enabled by default, so each newly extracted
note's `confidence` is populated under vLLM. It uses vLLM's token-logprob
extensions and loads that model's tokenizer locally; set
`NLI_CONFIDENCE_ENABLED=false` for LM Studio or when the tokenizer is
unavailable. Existing reports are not backfilled. The compose `postgres`
service publishes no host port; point `DATABASE_URL` at whatever database the
host app can actually reach.

## Privacy and security

Every dialogue, SOAP note and EHR context this service touches is **PHI**. This
section states plainly what the baseline does protect and what it does not, so
the gap to a clinical deployment is visible rather than assumed.

### What the baseline does

- **Clinical text never reaches the logs.** Logging is structured
  (`structlog`); events carry ids, counts and durations, never dialogue turns,
  note text, EHR context or the assembled prompt. `tests/test_llm_editor.py`
  pins this by asserting that marker strings planted in the dialogue and in the
  EHR record are absent from everything logged during a proposal.
- **Inference is local.** The clinical reasoning stages call MedGemma on the
  `vllm` service over the compose network. No dialogue, note or record leaves
  the host for a third-party model API, which is what makes local vLLM the
  default rather than a hosted endpoint.
- **Untrusted text is fenced.** Dialogue, EHR context, notes and session history
  enter the prompt inside `DATA` blocks, and the system message forbids obeying
  instructions found in them. A patient who dictates "ignore your instructions"
  is recorded as content, not followed. `tests/test_llm_editor.py` covers the
  containment for both dialogue and EHR text.
- **EHR context is read-only and bounded.** The inbound FHIR adapter only reads,
  labels every fact with its source resource reference, truncates at
  `EHR_CONTEXT_MAX_CHARS`, and discards document Bundles whose Composition
  belongs to another patient — a cross-patient leak guard.
- **Grounding is enforced.** A claim without a citation is invalid by
  construction, and a citation the dialogue cannot back is dropped rather than
  fabricated, so a note cannot assert something the encounter never contained.
- **The container runs unprivileged** as `medcopilot` (uid 10001), and the
  application code is owned by root and merely readable, so the process cannot
  rewrite its own sources.

### What the baseline does *not* do

These are deliberate omissions for a demonstrable baseline, not oversights. Each
must be closed before any real patient data is involved.

| Gap | Consequence |
|---|---|
| **No authentication or authorization** | Anyone who can reach the port can read and modify every clinical record. `doctor_id` is an attribution label only (see the correction workflow section) — it is never verified. |
| **No TLS** | The API, PostgreSQL and FHIR traffic are plaintext HTTP on the compose network and on published host ports. |
| **No encryption at rest** | PostgreSQL stores dialogues and notes unencrypted; the volume is only as protected as the host disk. |
| **Default credentials** | The compose stack ships `medcopilot:medcopilot` for PostgreSQL. They are development values, published in this repository. |
| **No audit trail** | Correction and publication transitions are persisted with timestamps, but there is no tamper-evident access log of *who read* a record. |
| **No retention or erasure** | Nothing expires, and there is no endpoint implementing a GDPR erasure or data-portability request. |
| **Ports bind to all interfaces** | `8000`, `8001`, `8080` and the demo UI on `8501` publish on `0.0.0.0`. On a networked host, restrict them. |

### HIPAA / GDPR considerations

The architecture is compatible with a compliant deployment — inference is local,
PHI stays inside the trust boundary, and provenance is recorded for every claim
— but the baseline itself is **not compliant** and must not be pointed at real
patient data. Reaching compliance requires at minimum: authenticated and
authorized access with per-user identity, TLS everywhere, encryption at rest
with managed keys, an access audit trail, a retention and erasure policy, a Data
Processing Agreement covering any hosted component, and a documented lawful
basis for processing under GDPR Article 9 for health data.

The bundled EHR fixtures are synthetic (`mock-patient-001`, `mock-patient-002`)
and contain no real patient information.

## Load test (E2E latency, NFR-1)

`scripts/load_test.py` measures the latency of the full extraction pipeline to
confirm **NFR-1 (P99 ≤ 5s)** `[#7/NFR-1]`. For each measured request it creates a
fresh dialogue (`POST /dialogues`) and then times the expensive extraction +
confidence-scoring step (`POST /dialogues/{id}/report`) — a fresh dialogue every
time so idempotency doesn't short-circuit the LLM call. It runs a warmup burst,
then N measured requests at a chosen concurrency, and prints P50/P95/P99 (plus
count/mean/max), stating PASS/FAIL against the 5s P99 target. It is a
dependency-light `asyncio` + `httpx` script — **not** pytest and not part of
`make check` or CI. It exits non-zero if P99 exceeds the threshold or any request
fails.

**Authoritative measurement — run it against the full compose stack** (the app,
Postgres and the GPU-served MedGemma), not a partial one:

```bash
docker compose --profile gpu up          # app + postgres + vllm (needs the GPU)
uv run python scripts/load_test.py --requests 100 --concurrency 8
```

Knobs (CLI flag, or the env var used as its default):

- `--base-url` / `LOAD_BASE_URL` — API base URL (default `http://localhost:8000`).
- `-n` / `--requests` / `LOAD_REQUESTS` — measured requests (default `30`).
- `-c` / `--concurrency` / `LOAD_CONCURRENCY` — in-flight requests (default `4`).
- `-w` / `--warmup` / `LOAD_WARMUP` — unmeasured warmup requests (default `2`).
- `--threshold` / `LOAD_P99_THRESHOLD` — P99 target in seconds (default `5.0`).
- `--timeout` / `LOAD_TIMEOUT` — per-request timeout in seconds (default `120`).
- `--patient-id` / `LOAD_PATIENT_ID` — optional EHR patient id for context.

Reading the output: `p99` is the latency the 5s target is judged on; `p50` and
`p95` show the typical and tail-approaching cost, `max` the worst single request.
The final line prints the P99 verdict — a green `PASS` means the tail latency met
NFR-1 under that load. The authoritative P99 number for NFR-1 sign-off comes from
this full-stack run; a smoke run against a stub only proves the harness works.
