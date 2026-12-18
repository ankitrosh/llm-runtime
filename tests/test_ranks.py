import pytest

from llm_runtime import Config, build, defaults


@pytest.mark.parametrize("workers", [1, 2, 5])
def test_order(workers):
    c = Config("source", workers=workers)
    assert defaults.ranks(c) == tuple(range(workers))
    assert list(build(c, ranks=lambda x: defaults.ranks(x)[::-1]).commands()) == list(
        reversed(range(workers))
    )


@pytest.mark.parametrize("ranks", [(0, 0), (1, 2), (0,), (False, 1), [0, 1]])
def test_invalid_ranks(ranks):
    with pytest.raises(ValueError):
        build(Config("x", 2), ranks=lambda c: ranks)
