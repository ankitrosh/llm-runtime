import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from llm_runtime import Config, build
from llm_runtime.deploy import Local
from llm_runtime.factory import load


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
                f"http://127.0.0.1:{runtime.plan.config.port}/v1/completions",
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

    runtime = build(Config(model, workers=1), **load("examples/native.py"))
    runtime.backend.smoke_test = True
    runtime.run(Smoke())
