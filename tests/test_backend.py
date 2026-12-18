import subprocess
import sys

import pytest

from llm_runtime import Config, build
from llm_runtime.runtime import check


class FakeBackend:
    """Test double only. No engine installed."""

    image = "test"

    def command(self, plan, rank, master, bind):
        return ["dummy", plan.model, str(rank)]


def test_bad_backend():
    fake = FakeBackend()
    fake.command = lambda *args: ["ok", None]
    with pytest.raises(ValueError, match="argv"):
        check(build(Config("x"), backend=fake))


def test_backend_contract_rejects_invalid_image_and_unstable_commands():
    backend = FakeBackend()
    runtime = build(Config("model", workers=1), backend=backend)
    backend.image = " "
    with pytest.raises(ValueError, match="image"):
        check(runtime)
    backend.image = "test"
    results = iter([["first"], ["second"]])
    backend.command = lambda *args: next(results)
    with pytest.raises(ValueError, match="deterministic"):
        check(runtime)


def test_reused_argv():

    class Backend:
        image = "double"

        def command(self, plan, rank, master, bind):
            shared[:] = ["serve", str(rank)]
            return shared

    shared = []
    runtime = build(Config("m", 2), backend=Backend())
    commands = check(runtime)
    shared.clear()
    assert commands == runtime.commands() == {0: ["serve", "0"], 1: ["serve", "1"]}


def test_fake_backend_does_not_load_adapter():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from llm_runtime import Config, build
from llm_runtime.runtime import check
class Double:
    image = "dummy"
    def command(self, *args):
        return ["test"]
assert check(build(Config("m",workers=1),backend=Double())) == {0:["test"]}
assert "llm_runtime.vllm" not in sys.modules and "vllm" not in sys.modules
""",
        ],
        check=True,
    )
