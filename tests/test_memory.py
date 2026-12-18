from unittest.mock import Mock

import pytest

from llm_runtime import Config, build, defaults
from llm_runtime.factory import load


@pytest.mark.parametrize("value", [True, float("nan"), 0, -1, 1.01])
def test_invalid_memory(value):
    with pytest.raises(ValueError):
        build(Config("x"), memory=lambda c: value)


def test_memory_delegation(monkeypatch):
    config = Config("original", workers=2)
    policy = Mock(return_value=0.83)
    monkeypatch.setattr(defaults, "memory", policy)
    plan = build(config, **load("examples/overrides.py")).plan
    policy.assert_called_once_with(config)
    assert plan.memory == 0.73
    assert plan.model == config.model and plan.ranks == (0, 1)
