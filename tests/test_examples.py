import json
import sys
from unittest.mock import Mock

import yaml

from llm_runtime import Config, build
from llm_runtime.deploy import Kubernetes, render


def test_cli(cli):
    assert "Qwen3-8B" in cli("plan", "--config", "examples/small.yaml").stdout
    assert "passed" in cli("test", "--overrides", "examples/overrides.py").stdout


def test_staged_cli(monkeypatch, cli):

    from llm_runtime import cli as entry
    from llm_runtime.runtime import Runtime

    args = ["--config", "examples/staged.yaml", "--overrides", "examples/staged.py"]
    assert cli("test", *args).returncode == 0
    result = cli("render", *args)
    assert result.returncode == 0, result.stderr
    _, *pods = yaml.safe_load_all(result.stdout)
    assert len(pods) == 2
    for pod in pods:
        spec = pod["spec"]
        assert spec["volumes"][1]["hostPath"]["path"] == "/srv/models"
        command = spec["containers"][0]["command"]
        assert command[command.index("--max-num-seqs") + 1] == "4"
        assert "--scheduler-cls" in command
    seen = []

    def capture(runtime, adapter, timeout):
        seen.extend(adapter.renderer(runtime, "llm"))

    monkeypatch.setattr(Runtime, "run", capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-runtime",
            "deploy",
            *args,
            "--live",
            "--target",
            "kubernetes",
            "--context",
            "ctx",
            "--namespace",
            "ns",
        ],
    )
    entry.main()
    assert seen[1:] == pods


def test_staged_renderer():
    from functools import partial
    from runpy import run_path

    staged = run_path("examples/staged.py")["renderer"]
    renderer = partial(staged, directory="/var/models", package="runtime")
    adapter = Kubernetes("ctx", "test", renderer=renderer)
    adapter.call = Mock(return_value="")
    runtime = build(Config("/models/example", 2))
    adapter.start(runtime)
    service, *pods = [json.loads(c.kwargs["data"]) for c in adapter.call.call_args_list]
    assert service == next(render(runtime, adapter.name))
    assert len(pods) == 2
    for pod in pods:
        spec = pod["spec"]
        engine = spec["containers"][0]
        assert spec["volumes"][1]["hostPath"]["path"] == "/var/models"
        assert spec["volumes"][2]["configMap"]["name"] == "runtime"
        assert all(m["readOnly"] for m in engine["volumeMounts"][1:])
        assert engine["command"][2] == "/models/example"
        assert {"name": "HF_HUB_OFFLINE", "value": "1"} in engine["env"]
    adapter.stop()


def test_family_examples():
    from llm_runtime import read

    assert read("examples/other.yaml").model == "facebook/opt-125m"
    assert read("examples/two.yaml") == Config("Qwen/Qwen3-14B", workers=2)
