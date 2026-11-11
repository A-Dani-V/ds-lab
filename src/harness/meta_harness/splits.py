"""Search, validation and test exams for the harness search, chosen by exam name only."""

from __future__ import annotations

import random
from pathlib import Path

from harness.exams import EXAMS_DIR

#: Exams whose rubric comes from an official solution: the held-out test set.
OFFICIAL = frozenset({
    "erfa_physikiii_bfyvac29", "erfa_mathematikiii_m0kj6fp1", "erfa_mathematikiii_0_pifr77kc",
    "erfa_metamorphoseundmagmatismusii_s475u9b8", "erfa_kartenpraktikumi_ja9djbrh",
    "erfa_kartenpraktikumi_k9mytfrn", "erfa_mineralresourcesi_86watajs", "erfa_oredeposits_wxfi8saf",
})
#: Number of drafted-rubric exams the proposer sees; the rest are the validation set.
SEARCH_SIZE = 13
SEED = 0


def graded_exams(exams_dir: Path = EXAMS_DIR) -> list[str]:
    """Names of all exams with grading files."""
    return sorted(p.parent.name for p in exams_dir.glob("*/exam_config.json"))


def splits(exams_dir: Path = EXAMS_DIR) -> dict[str, list[str]]:
    """``{"search": [...], "validation": [...], "test": [...]}``: a fixed random split of the drafted exams."""
    exams = graded_exams(exams_dir)
    drafted = [e for e in exams if e not in OFFICIAL]
    random.Random(SEED).shuffle(drafted)
    return {"search": sorted(drafted[:SEARCH_SIZE]), "validation": sorted(drafted[SEARCH_SIZE:]),
            "test": sorted(e for e in exams if e in OFFICIAL)}
