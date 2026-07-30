# NLI label mining

Offline mining of training labels for the note-level confidence scorer
`[#11/FR-3]`. It reads decisions clinicians already made and turns them into
`(premise, hypothesis, label)` records.

**This package does not train, fine-tune, score or call a model.** It produces a
corpus; training on it is out of scope for story #11 and lives nowhere in this
repository. `src/nli/` (the vLLM NLI scorer) is the *consumer* of such a corpus,
not part of the miner.

## The record

| Field | Meaning |
|---|---|
| `premise` | canonical dialogue rendering (`soap.nli_scorer.render_dialogue`) |
| `hypothesis` | canonical note rendering (`soap.nli_scorer.render_note`) — no citations |
| `label` | `entailment` / `not_entailment` |
| `weight` | `hard` (human ruled on this exact content) / `soft` (weak supervision) |
| `granularity` | `note` or `assessment` — separate streams, never mixed |
| `source`, `event` | which decision channel, and which concrete action |
| `dialogue_id`, `report_id`, `note_group_id` | grouping; `note_group_id` is the lineage anchor |
| `pair_id` | set on exactly the two records of a before/after pair |
| `selection_bias` | reviewer, review time and correction state |

Premise and hypothesis are rendered by the **same functions the live scorer
uses**. That is deliberate: a corpus rendered any other way would train for an
input format production never emits.

## Physician corrections (T35, source `physician`)

Mined from a doctor's story-#8 correction once it is verified; a draft is
mid-edit and carries no verdict yet.

| Doctor's action | Label | Weight |
|---|---|---|
| verified a note unchanged | entailment | hard |
| edited a note | original `not_entailment`, corrected `entailment` (shared `pair_id`) | hard |
| deleted a note | `not_entailment` | **soft** |
| wrote their own note | entailment | hard |
| changed the ICD | assessment stream, see below | hard |

Deletion is soft on purpose: a note may be dropped as a duplicate or as out of
scope, not because the dialogue fails to support it.

The doctor-added mapping goes beyond the literal T35 table, which only covers
what happened to *generated* notes. It is included because a clinician-authored,
verified note is the cleanest positive the workflow produces, and it carries its
own `note_doctor_added` event so it can be filtered back out.

### Why coding has its own stream

`render_note` renders claim text only — never ICD. So a note that was only
re-coded renders **identically** before and after, and labelling that at note
level would put `entailment` and `not_entailment` on one identical string. The
`assessment` stream exists to carry that signal, and its hypothesis does spell
the coding out (`Assessment: Pneumonia. [ICD J18.9 …]`).

The pair is emitted whenever the coding changed, not only when the prose was
untouched, so the signal survives an edit that changed both. The streams stay
separate either way.

## LLM-editor decisions (T40, source `llm_editor`)

Mined from the story-#12 durable proposal log. Decisions are read **per
operation**, never per proposal: a doctor may accept one operation and reject
the next, and a proposal-level verdict would smear them together.

| Doctor's decision | Label | Weight |
|---|---|---|
| accepted an update | before `not_entailment`, proposed `entailment` (pair) | hard |
| accepted an add | `entailment` | hard |
| accepted a delete | `not_entailment` | **soft** |
| rejected an update | before `entailment`, proposed `not_entailment` (pair) | hard |
| rejected an add | `not_entailment` | hard |
| rejected a delete | the kept note `entailment` | hard |

This source is richer than physician corrections in one respect: it records the
**rejected variant**, text the correction aggregate never stores because it was
never applied.

### Two things that are not verdicts

- **Pending** operations — the doctor has not decided yet.
- **Auto-rejects.** When a doctor edits the correction by hand, the active
  proposal's pending operations are rejected automatically and stamped
  `AUTO_REJECT_DOCTOR_EDIT` (`"doctor_edit"`). That marks the proposal *stale*,
  not wrong: the doctor never looked at it. Mining them would put labels in the
  corpus that nobody ever gave, so they are skipped.

## EHR publication (T41, source `publication`)

Mined from the **immutable snapshot** of what was released to the record, not
from the live aggregates: a snapshot is hash-addressed and carries its own
dialogue turns, notes and lineage.

| Publication fact | Label | Weight |
|---|---|---|
| a note was released | `entailment` | hard |
| an original was superseded | `not_entailment` | hard |
| an original never made it | `not_entailment` | **soft** |

Only a **delivered** publication is mined; one still awaiting delivery has not
reached the record yet, and will be picked up by a later run.

Weights deliberately match the physician source. Publication raises the
*authority* of a label, not its meaning — a note dropped before release is still
only weak evidence against itself.

## Deduplication

Records are keyed by **clinical event** — the training pair itself: granularity,
dialogue and hypothesis — deliberately *excluding* the label and the lineage
ids. Two consequences:

- re-running the miner over the same data collapses onto itself, so mining is
  idempotent;
- when two sources disagree about the same note content, one wins instead of
  both contradictory labels reaching the corpus.

Precedence is `publication` → `physician` → `llm_editor`, ordered by the
strength of the human commitment behind the label: releasing a note into the
patient's permanent record is a firmer statement than verifying it in the app,
which is firmer than a verdict passed on a machine-proposed variant. Within one
source, a hard label outranks a soft one.

If deduplication removes one half of a pair, the survivor keeps its label but
loses its `pair_id`: a pair id promises exactly two records, and a valid
standalone label is better dropped from the pair than dropped entirely.

## Selection bias

Only reports a clinician actually opened ever produce labels, so the corpus is
**not a random sample of production traffic** `[#11]`. Every record carries the
reviewer and correction state, and the T41 manifest repeats the warning at
corpus level. Metrics computed on this corpus describe reviewed encounters, not
all encounters.

## Usage

```python
from nli_mining import MineNliLabels, ReviewedEncounter

records = MineNliLabels().run(
    [
        ReviewedEncounter(
            dialogue=dialogue,
            report=report,
            correction=correction,
            editor_session=session,   # optional
            publication=publication,  # optional
        )
    ]
)
```

`MineNliLabels` is extensible by source: pass `sources=[...]` to narrow or add a
channel. Every miner is pure — an encounter in, records out, no database, no
model, no wall clock — which is what makes it testable from fixtures and safe to
re-run.

## Building the corpus

```python
from nli_mining import build_corpus, export_corpus

corpus = build_corpus(records)          # split by dialogue + manifest
export_corpus(corpus, Path("data/nli_corpus"))
```

Or end to end against the database:

```bash
DATABASE_URL=postgresql+asyncpg://... PYTHONPATH=src \
    uv run python scripts/mine_nli_corpus.py --out data/nli_corpus
```

That writes `train.jsonl` / `validation.jsonl` / `test.jsonl` (empty splits are
skipped) plus `manifest.json`, into a **gitignored** directory: a corpus is
derived data and, mined from clinical dialogue, is not something to commit.

### The split is by dialogue, never by record

Records of one encounter share a premise, and the two halves of an edit differ
by a few words. Splitting per record would put those on both sides of the
train/test line and the evaluation would be measuring memorisation.

Assignment hashes the dialogue id rather than shuffling, which buys two things:
re-running yields the identical split, and **adding dialogues leaves the
existing ones where they were** — the corpus can grow without silently
invalidating every metric measured against the previous version.

### The manifest

Carries the schema version, a content hash, per-source / per-event / per-label /
per-weight / per-granularity / per-split counts, dialogue counts per split, the
number of pairs, and both standing warnings (selection bias, and that no model
was trained to produce any of it).

It has **no timestamp** on purpose: a manifest that changed every run would make
re-mining look like a new corpus. The content hash identifies it instead, and it
ignores input order, so two runs over the same data produce byte-identical
files.
