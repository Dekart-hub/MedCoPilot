"""Offline NLI label mining: human decisions in, training records out [#11/FR-3].

See ``README.md`` in this package. Nothing here trains, scores or calls a model.
"""

from .corpus import (
    NOT_A_TRAINING_ARTEFACT,
    SELECTION_BIAS_WARNING,
    InvalidSplitRatios,
    NliCorpus,
    Split,
    SplitRatios,
    assign_split,
    build_corpus,
    content_hash,
)
from .export import export_corpus
from .llm_editor import LlmEditorDecisionMiner
from .miner import MineNliLabels, deduplicate
from .physician import PhysicianCorrectionMiner
from .publication import PublicationLabelMiner
from .record import (
    SCHEMA_VERSION,
    SOURCE_PRECEDENCE,
    Granularity,
    InvalidRecord,
    LabelSource,
    LabelWeight,
    NliLabel,
    NliLabelRecord,
    SelectionBias,
    SourceEvent,
)
from .source import EncounterMismatch, NliLabelMiner, ReviewedEncounter

__all__ = [
    "NOT_A_TRAINING_ARTEFACT",
    "SCHEMA_VERSION",
    "SELECTION_BIAS_WARNING",
    "SOURCE_PRECEDENCE",
    "EncounterMismatch",
    "Granularity",
    "InvalidRecord",
    "InvalidSplitRatios",
    "LabelSource",
    "LabelWeight",
    "LlmEditorDecisionMiner",
    "MineNliLabels",
    "NliCorpus",
    "NliLabel",
    "NliLabelMiner",
    "NliLabelRecord",
    "PhysicianCorrectionMiner",
    "PublicationLabelMiner",
    "ReviewedEncounter",
    "SelectionBias",
    "SourceEvent",
    "Split",
    "SplitRatios",
    "assign_split",
    "build_corpus",
    "content_hash",
    "deduplicate",
    "export_corpus",
]
