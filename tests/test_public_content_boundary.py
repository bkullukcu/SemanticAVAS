"""Check public checkout text for non-public editorial identifiers and phrases."""
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Split expressions so the check does not flag its own source.
_PATTERNS = (
    r"\bsoft" r"warex\b",
    r"\bsoft" r"x\b",
    r"\b[a-z]{2,12}-d-\d{2}-\d{4,}\b",
    r"\bmanu" r"script(?:s)?\b",
    r"\bref" r"eree(?:s)?\b",
    r"\breview" r"er(?:s)?\b",
    r"\breview" r"er[_-]",
    r"\breview[_ -]+" r"response\b",
    r"\bpeer[_ -]+review[_ -]+" r"revision\b",
    r"\bmajor[_ -]+" r"revision\b",
    r"\bpaper[_ -]+(?:sub" r"mission|review|re" r"buttal)\b",
    r"\b(?:journal|editorial)[_ -]+(?:sub" r"mission|decision|response)\b",
    r"\bre" r"buttal\b",
    r"\bre" r"submission\b",
)
_PRIVATE = re.compile("|".join(_PATTERNS), re.IGNORECASE)


def test_pattern_contract():
    for value in ("soft" + "warex", "SO" + "FTX" + "-D-26-12345",
                  "manu" + "script", "review" + "er_benchmark.py",
                  "review_" + "response.md", "paper_" + "submission",
                  "ref" + "eree"):
        assert _PRIVATE.search(value)
    for value in ("code review", "review threads", "scientific validation",
                  "software release", "published reference",
                  "Research software preview"):
        assert not _PRIVATE.search(value)


def test_public_checkout_text():
    if not (ROOT / ".git").exists():
        pytest.skip("Tracked-tree check requires a Git checkout")
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    violations = 0
    for name in raw.decode("utf-8").split("\0"):
        if not name:
            continue
        path = ROOT / name
        if _PRIVATE.search(name):
            violations += 1
        if not path.is_file() or path.is_symlink():
            continue
        data = path.read_bytes()
        if b"\x00" in data:
            continue
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if _PRIVATE.search(content):
            violations += 1
    # Avoid echoing potentially confidential file names or matched text.
    assert not violations, (
        f"{violations} public-tree terminology findings; inspect privately "
        "and remove non-public material before integration."
    )
