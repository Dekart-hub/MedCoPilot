"""Offline NLI label mining: human decisions in, training records out [#11/FR-3].

See ``README.md`` in this package. Nothing here trains, scores or calls a model.
"""

from .llm_editor import LlmEditorDecisionMiner
from .miner import MineNliLabels, deduplicate
from .physician import PhysicianCorrectionMiner
from .record import (
    SCHEMA_VERSION,
    SOURCE_PRECEDENCE,
    Granularity,
    LabelSource,
    LabelWeight,
    NliLabel,
    NliLabelRecord,
    SelectionBias,
    SourceEvent,
)
from .source import EncounterMismatch, NliLabelMiner, ReviewedEncounter

__all__ = [
    "SCHEMA_VERSION",
    "SOURCE_PRECEDENCE",
    "EncounterMismatch",
    "Granularity",
    "LabelSource",
    "LabelWeight",
    "LlmEditorDecisionMiner",
    "MineNliLabels",
    "NliLabel",
    "NliLabelMiner",
    "NliLabelRecord",
    "PhysicianCorrectionMiner",
    "ReviewedEncounter",
    "SelectionBias",
    "SourceEvent",
    "deduplicate",
]
