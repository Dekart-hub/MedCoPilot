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

## Deduplication

Records are keyed by **clinical event** — the training pair itself: granularity,
dialogue and hypothesis — deliberately *excluding* the label and the lineage
ids. Two consequences:

- re-running the miner over the same data collapses onto itself, so mining is
  idempotent;
- when two sources disagree about the same note content, one wins instead of
  both contradictory labels reaching the corpus.

Precedence is `physician` → `publication` → `llm_editor`, ordered by how
directly the human ruled on that exact content: a doctor's own verified version
outranks the release of that version to the record, which outranks a verdict
passed on a machine-proposed variant. Within one source, a hard label outranks a
soft one.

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
            editor_session=session,  # optional: omit and only physician labels are mined
        )
    ]
)
```

`MineNliLabels` is extensible by source: pass `sources=[...]` to add a channel.
Every miner is pure — an encounter in, records out, no database, no model, no
wall clock — which is what makes it testable from fixtures and safe to re-run.
