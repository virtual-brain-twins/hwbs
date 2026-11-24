"""The code shown in the documentation pages runs, so that it cannot drift from the API."""

import re
from pathlib import Path

import numpy as np

DOCS = Path(__file__).parent.parent / "docs"


def python_blocks(page: Path) -> list[str]:
    return re.findall(r"```python\n(.*?)```", page.read_text(), flags=re.S)


def test_index_example():
    (code,) = python_blocks(DOCS / "index.md")
    namespace: dict = {}
    exec(code, namespace)
    data = namespace["res"]["cortex"][0].data
    assert data.shape == (1000, 8, 1)
    assert np.isfinite(data).all()
    assert np.isfinite(namespace["res"]["thalamus"][0].data).all()
