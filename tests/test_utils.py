"""Tests für Hilfsfunktionen."""
import re
import shutil

import pytest

from cfu.utils import git_commit


@pytest.mark.skipif(shutil.which("git") is None, reason="git nicht installiert")
def test_git_commit_not_empty():
    # Regression: git_commit() war wegen fehlendem «HEAD» immer leer.
    c = git_commit()
    assert re.fullmatch(r"[0-9a-f]{7,}(\+dirty)?", c), c
    assert git_commit(short=False).split("+")[0].__len__() == 40
