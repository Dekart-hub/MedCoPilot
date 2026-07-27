#!/usr/bin/env python3
"""Mine the NLI corpus from the database and export it  [#11/FR-3][#97/T41].

An offline, operator-run job — **not** a pytest test and not part of CI. It
reads decisions clinicians already recorded (corrections, LLM-editor verdicts,
EHR publications), turns them into labelled pairs, splits them by dialogue and
writes JSONL plus a manifest.

It **does not train anything.** It builds a corpus; what anyone does with that
corpus afterwards is outside story #11.

Re-running is safe and cheap: mining is deduplicated, the split is derived from
dialogue ids rather than shuffled, and the manifest carries a content hash
instead of a timestamp — so an unchanged database produces byte-identical files.

Run it against the same database the app uses:

    DATABASE_URL=postgresql+asyncpg://... PYTHONPATH=src \\
        uv run python scripts/mine_nli_corpus.py --out data/nli_corpus

Every report that has a correction is considered; those still in draft yield
nothing, because a draft is mid-edit and carries no verdict yet.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sqlalchemy.ext.asyncio import (  # noqa: E402
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from dialogue.sqlalchemy_repository import SqlAlchemyDialogueRepository  # noqa: E402
from ehr.publication_sqlalchemy_repository import (  # noqa: E402
    SqlAlchemyEhrPublicationRepository,
)
from nli_mining import (  # noqa: E402
    MineNliLabels,
    ReviewedEncounter,
    SplitRatios,
    build_corpus,
    export_corpus,
)
from soap.correction_sqlalchemy_repository import (  # noqa: E402
    SqlAlchemySoapReportCorrectionRepository,
)
from soap.proposal_sqlalchemy_repository import (  # noqa: E402
    SqlAlchemyCorrectionEditorSessionRepository,
)
from soap.sqlalchemy_repository import SqlAlchemySoapReportRepository  # noqa: E402

_DEFAULT_OUT = Path("data/nli_corpus")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=_DEFAULT_OUT,
        help=f"output directory, gitignored (default: {_DEFAULT_OUT})",
    )
    parser.add_argument("--train", type=float, default=0.8, help="share of dialogues (0.8)")
    parser.add_argument("--validation", type=float, default=0.1, help="share (0.1)")
    parser.add_argument("--test", type=float, default=0.1, help="share (0.1)")
    return parser.parse_args()


async def collect_encounters(session: AsyncSession) -> list[ReviewedEncounter]:
    """Load every report that has a correction, with whatever else it carries."""
    reports = SqlAlchemySoapReportRepository(session)
    corrections = SqlAlchemySoapReportCorrectionRepository(session)
    sessions = SqlAlchemyCorrectionEditorSessionRepository(session)
    publications = SqlAlchemyEhrPublicationRepository(session)
    dialogues = SqlAlchemyDialogueRepository(session)

    encounters: list[ReviewedEncounter] = []
    for summary in await reports.list_summaries():
        correction = await corrections.get_by_source_report_id(summary.report_id)
        if correction is None:
            continue
        report = await reports.get(summary.report_id)
        dialogue = await dialogues.get(summary.dialogue_id)
        if report is None or dialogue is None:
            continue
        encounters.append(
            ReviewedEncounter(
                dialogue=dialogue,
                report=report,
                correction=correction,
                editor_session=await sessions.get_for_correction(correction.id),
                publication=await publications.get_by_correction_id(correction.id),
            )
        )
    return encounters


async def main() -> int:
    args = parse_args()
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("DATABASE_URL is required", file=sys.stderr)
        return 2

    ratios = SplitRatios(train=args.train, validation=args.validation, test=args.test)
    engine = create_async_engine(database_url)
    try:
        maker = async_sessionmaker(engine, expire_on_commit=False)
        async with maker() as session:
            encounters = await collect_encounters(session)
    finally:
        await engine.dispose()

    records = MineNliLabels().run(encounters)
    corpus = build_corpus(records, ratios)
    written = export_corpus(corpus, args.out)

    manifest = corpus.manifest
    print(f"encounters   {len(encounters)}")
    print(f"records      {manifest['total_records']}  (dialogues: {manifest['dialogues']})")
    print(f"by source    {manifest['counts']['by_source']}")
    print(f"by split     {manifest['counts']['by_split']}")
    print(f"content hash {manifest['content_hash'][:16]}")
    for path in written:
        print(f"wrote        {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
