import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from llm_runtime import Config, build
from llm_runtime.deploy import Local, render
from llm_runtime.factory import load


def test_native_argv():
    _, *pods = render(build(Config("demo", 2), **load("examples/native.py")))
    for pod in pods:
        container = pod["spec"]["containers"][0]
        assert container["image"] == "llm-runtime-trace:0.11.2"
        args = container["command"]
        assert (
            args[args.index("--scheduler-cls") + 1]
            == "llm_runtime.scheduler.TraceScheduler"
        )


@pytest.mark.skipif(
    os.getenv("RUN_GPU") != "1", reason="requires Linux GPU and staged model"
)
def test_native_live(tmp_path, monkeypatch):
    model = str(Path(os.environ["LOCAL_MODEL"]).resolve(strict=True))
    marker = tmp_path / "scheduled"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("LLM_RUNTIME_MARKER", str(marker))

    class Smoke(Local):
        def monitor(self):
            payload = json.dumps(
                {"model": model, "prompt": "Two plus two is", "max_tokens": 4}
            ).encode()
            req = Request(
                "http://127.0.0.1:8000/v1/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=90) as response:
                assert json.load(response)["usage"]["completion_tokens"] > 0
            assert marker.exists()

    build(Config(model), **load("examples/native.py")).run(Smoke())


def test_scheduler_delegates(monkeypatch, tmp_path):
    """Exercise extension logic with a stub parent, without importing the engine."""
    import importlib.metadata
    import runpy
    import sys
    from types import SimpleNamespace

    import llm_runtime

    output = SimpleNamespace(total_num_scheduled_tokens=0)

    class Parent:
        def schedule(self):
            return output

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.11.2")
    monkeypatch.setitem(
        sys.modules, "vllm.v1.core.sched.scheduler", SimpleNamespace(Scheduler=Parent)
    )
    marker = tmp_path / "marker"
    monkeypatch.setenv("LLM_RUNTIME_MARKER", str(marker))
    path = Path(llm_runtime.__file__).with_name("scheduler.py")
    scheduler = runpy.run_path(str(path), run_name="llm_runtime.stub")[
        "TraceScheduler"
    ]()
    assert scheduler.schedule() is output
    assert not marker.exists()
    output.total_num_scheduled_tokens = 1
    assert scheduler.schedule() is output
    assert marker.is_file()
