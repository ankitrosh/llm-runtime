from unittest.mock import Mock

import pytest

from llm_runtime import Config, build, defaults


def test_selection():
    config = Config("original", workers=3)
    hook = Mock(return_value="resolved")
    plan = build(config, model=hook).plan
    hook.assert_called_once_with(config)
    assert plan.model == "resolved"
    assert plan.config.model == "original"
    assert plan.ranks == defaults.ranks(config)
    assert plan.memory == defaults.memory(config)


def test_invalid_model():
    with pytest.raises(ValueError):
        build(Config("x"), model=lambda c: "--bad")


def test_model_failure():
    with pytest.raises(RuntimeError, match="selection failed"):
        build(Config("x"), model=Mock(side_effect=RuntimeError("selection failed")))
