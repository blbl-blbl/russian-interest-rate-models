"""Guard the research notebooks against syntactically invalid code edits.

This does NOT enforce that notebook outputs are empty; rendered research
results are allowed. Integration runs require local Parquet snapshots.
"""

import ast
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    ROOT / "notebooks" / "05_ruonia_average_rate.ipynb",
    ROOT / "notebooks" / "06_policy_rate_probabilistic_forecast.ipynb",
    ROOT / "notebooks" / "07_policy_rate_monte_carlo.ipynb",
]


@pytest.mark.parametrize("filename", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_code_compiles(filename):
    notebook = json.loads(filename.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for i, cell in enumerate(code_cells):
        source = "".join(cell["source"])
        compile(source, f"{filename.name}:code_{i}", "exec")


def test_notebook_crps_known_discrete_distributions():
    filename = NOTEBOOKS[1]
    notebook = json.loads(filename.read_text(encoding="utf-8"))
    ns = {"np": np}
    found = False
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for statement in tree.body:
            if isinstance(statement, ast.FunctionDef) and statement.name == "discrete_crps":
                unit = ast.Module(body=[statement], type_ignores=[])
                exec(compile(unit, filename.name, "exec"), ns)
                found = True
                break
        if found:
            break
    assert found, "Notebook 06 must define discrete_crps"
    scoring = ns["discrete_crps"]
    assert scoring([0], [1], 0) == pytest.approx(0.0)
    assert scoring([0], [1], 0.5) == pytest.approx(0.5)
    assert scoring([0, 1], [0.5, 0.5], 0) == pytest.approx(0.25)
    assert scoring([0, 1], [0.5, 0.5], 0.5) == pytest.approx(0.25)
