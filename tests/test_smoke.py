import importlib

import pytest

MODULES = [
    "scene", "checker", "solver", "executor", "agents", "llm", "run", "evaluate", "stats", "api",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(f"c5.{name}")
