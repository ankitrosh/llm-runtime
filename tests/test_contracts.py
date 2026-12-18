import subprocess
import sys

import pytest

from llm_runtime import Config, build, read
from llm_runtime.factory import load
from llm_runtime.runtime import check


class FakeBackend:
    """Test double only. No engine installed."""

    image = "test"

    def command(self, plan, rank, master, bind):
        return ["dummy", plan.model, str(rank)]


@pytest.mark.parametrize("path,expected", [(None, 0.9), ("examples/overrides.py", 0.8)])
def test_contract(path, expected):
    c = read("config.yaml")
    runtime = build(c, **load(path))
    args = check(runtime)[0]
    assert args[2] == c.model == "Qwen/Qwen3-14B"
    assert args[args.index("--gpu-memory-utilization") + 1] == str(expected)
    assert runtime.plan.ranks == (0,)


def test_replace():
    calls = []

    def swap(c):
        calls.append(c.model)
        return "other"

    r = build(Config("original"), model=swap, backend=FakeBackend())
    assert check(r) == {0: ["dummy", "other", "0"]}
    assert calls == ["original"]


@pytest.mark.parametrize(
    "kw",
    [
        {"memory": lambda c: True},
        {"memory": lambda c: float("nan")},
        {"model": lambda c: "--bad"},
        {"ranks": lambda c: (0, 0)},
        {"ranks": lambda c: (1, 2)},
    ],
)
def test_invalid(kw):
    with pytest.raises(ValueError):
        build(Config("x", 2), **kw)


def test_bad_backend():
    fake = FakeBackend()
    fake.command = lambda *args: ["ok", None]
    with pytest.raises(ValueError, match="argv"):
        check(build(Config("x"), backend=fake))


def test_exception():
    with pytest.raises(ZeroDivisionError):
        build(Config("x"), memory=lambda c: 1 / 0)


@pytest.mark.parametrize("failure", ["start", "wait_ready", "monitor", None])
def test_lifecycle(failure):
    events = []

    class FakeDeployment:
        def __getattr__(self, name):
            def action(*args):
                events.append(name)
                if name == failure:
                    raise RuntimeError(name)

            return action

    run = build(Config("x"), backend=FakeBackend()).run
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run(FakeDeployment())
    else:
        run(FakeDeployment())
    order = ["start", "wait_ready", "monitor"]
    assert events == order[: order.index(failure) + 1 if failure else 3] + ["stop"]


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "llm_runtime.cli", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def test_cli():
    assert "Qwen3-8B" in cli("plan", "--config", "examples/small.yaml").stdout
    assert "passed" in cli("test", "--overrides", "examples/overrides.py").stdout


@pytest.mark.parametrize(
    "code,message",
    [
        ("typo=1", "typo"),
        ("raise RuntimeError('broken')", "broken"),
        ("memory=3", "callable"),
    ],
)
def test_explicit(tmp_path, code, message):
    path = tmp_path / "custom.py"
    path.write_text(code)
    result = cli("test", "--overrides", str(path))
    assert result.returncode and message in result.stderr


def test_safe(tmp_path):
    import yaml

    path = tmp_path / "config"
    path.write_text("!!python/object:foo {}")
    with pytest.raises(yaml.YAMLError):
        read(path)


def test_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, llm_runtime; assert 'vllm' not in sys.modules and 'llm_runtime.vllm' not in sys.modules",
        ],
        check=True,
    )


def test_no_fallback():
    with pytest.raises(TypeError, match="backend"):
        build(Config("m"), backend=None)


@pytest.mark.parametrize(
    "kw",
    [
        {"port": 0},
        {"port": 29500},
        {"workers": True},
        {"gpus": -1},
        {"master_port": 65536},
    ],
)
def test_endpoints(kw):
    with pytest.raises(ValueError):
        Config("x", **kw)
