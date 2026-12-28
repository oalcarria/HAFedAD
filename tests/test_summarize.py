"""Run tags of the additional experiments are parsed into their base configuration and data fraction."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize import split_tag  # noqa: E402


@pytest.mark.parametrize("tag, expected", [
    ("", ("", 100.0)),
    ("f5", ("", 5.0)),
    ("f20", ("", 20.0)),
    ("nocons", ("nocons", 100.0)),
    ("nocons-f1", ("nocons", 1.0)),
    ("r40", ("r40", 100.0)),
    (None, ("", 100.0)),
])
def test_split_tag(tag, expected):
    assert split_tag(tag) == expected
