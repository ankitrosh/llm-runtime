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


def smoke_runtime(model):
    runtime = build(Config(model), **load("examples/native.py"))
    runtime.backend.smoke_test = True
    return runtime


def test_smoke_plan():
    args = smoke_runtime("/models/Qwen3-8B").commands()[0]
    assert args[args.index("--max-model-len") + 1] == "2048"
    assert args[args.index("--max-num-seqs") + 1] == "1"
    assert "--enforce-eager" in args
    assert "--scheduler-cls" in args
    assert "--max-model-len" not in build(Config("demo")).commands()[0]


@pytest.mark.skipif(
    os.getenv("RUN_GPU") != "1", reason="requires Linux GPU and staged model"
)
def test_native_live(tmp_path, monkeypatch):
    model = str(Path(os.environ["LOCAL_MODEL"]).resolve(strict=True))
    assert Path(model).is_dir() and (Path(model) / "config.json").is_file()
    marker = tmp_path / "scheduled"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("LLM_RUNTIME_MARKER", str(marker))

    class Smoke(Local):
        def monitor(self):
            assert not marker.exists(), "scheduler ran before the test request"
            payload = json.dumps(
                {
                    "model": model,
                    "prompt": "Two plus two is",
                    "max_tokens": 16,
                    "temperature": 0,
                }
            ).encode()
            req = Request(
                "http://127.0.0.1:8000/v1/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=90) as response:
                result = json.load(response)
            assert result["model"] == model
            assert 0 < result["usage"]["completion_tokens"] <= 16
            assert result["choices"][0]["text"].strip()
            assert result["choices"][0]["finish_reason"] in ("stop", "length")
            assert marker.is_file(), "TraceScheduler did not schedule tokens"

    smoke_runtime(model).run(Smoke())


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


def test_worker_version_guard(monkeypatch):
    import importlib.metadata

    from llm_runtime.vllm import VLLM

    backend = VLLM()
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.11.2+cu129")
    backend.verify_local()
    for unsupported in ("0.11.3", "0.11.2+unknown"):
        monkeypatch.setattr(
            importlib.metadata, "version", lambda name, value=unsupported: value
        )
        with pytest.raises(RuntimeError, match="install vllm"):
            backend.verify_local()
