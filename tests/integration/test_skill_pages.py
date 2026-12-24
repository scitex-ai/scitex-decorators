"""The Python examples of the skill pages and the README can be run."""

import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pandas")
pytest.importorskip("xarray")
pytest.importorskip("joblib")

import scitex_decorators

SKILLS = Path(scitex_decorators.__file__).parent / "_skills" / "scitex-decorators"
EXAMPLES = [
    pytest.param(code, id=f"{page.name}-{number}")
    for page in sorted(SKILLS.glob("*.md"))
    for number, code in enumerate(
        re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
    )
    if "import scitex." not in code  # the umbrella package is not installed here
]


@pytest.fixture
def names():
    """What an example may use; auto-order is switched off again afterwards."""
    yield {"x": np.ones((6, 2)), "__name__": "example"}
    scitex_decorators.disable_auto_order()


@pytest.mark.parametrize("code", EXAMPLES)
def test_example_of_a_skill_page_runs(code, names):
    # Arrange
    # The bodies are "...", so a batch gives None; let them return the input.
    runnable = re.sub(r"(def \w+\(x\):.*?)\.\.\.", r"\1return x", code, flags=re.S)
    # Act
    exec(compile(runnable, "example", "exec"), names)
    # Assert
    assert len(names) > 2


if __name__ == "__main__":
    import os

    pytest.main([os.path.abspath(__file__)])
