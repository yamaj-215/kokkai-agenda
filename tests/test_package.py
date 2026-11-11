import re
import tomllib
from pathlib import Path

import kokkai_agenda


def test_version_is_semver_like():
    assert re.fullmatch(r"\d+\.\d+\.\d+", kokkai_agenda.__version__)


def test_version_matches_pyproject():
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert kokkai_agenda.__version__ == declared["version"]
