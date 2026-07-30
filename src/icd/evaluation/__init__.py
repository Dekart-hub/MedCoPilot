"""Offline evaluation of the ICD resolver on a labelled corpus (T30).

Library-first: story #16 imports :func:`evaluate` and the metric functions
directly; ``scripts/eval_icd.py`` is a thin CLI over the same API.
"""

from .corpus import CorpusManifest, EvalCase, EvalCorpus, load_corpus
from .evaluator import (
    CodeSystemMismatch,
    EvalReport,
    ResolverConfig,
    ensure_comparable,
    evaluate,
)
from .metrics import Prf, ancestors, category, expand_with_ancestors, macro_prf, micro_prf
from .report import report_to_dict, write_report

__all__ = [
    "CodeSystemMismatch",
    "CorpusManifest",
    "EvalCase",
    "EvalCorpus",
    "EvalReport",
    "Prf",
    "ResolverConfig",
    "ancestors",
    "category",
    "ensure_comparable",
    "evaluate",
    "expand_with_ancestors",
    "load_corpus",
    "macro_prf",
    "micro_prf",
    "report_to_dict",
    "write_report",
]
