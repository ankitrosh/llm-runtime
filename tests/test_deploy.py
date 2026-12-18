import json
from unittest.mock import Mock

import pytest
import yaml
from test_contracts import cli

from llm_runtime import Config, build
from llm_runtime.deploy import Kubernetes, Local, render


@pytest.mark.parametrize("n", [1, 2, 3])
def test_render(n):
    r = build(Config("example", n, 2))
    service, *pods = render(r)
    assert service["spec"]["publishNotReadyAddresses"]
    assert len(pods) == n
    for rank, pod in enumerate(pods):
        c = pod["spec"]["containers"][0]
        args = c["command"]
        assert args[:3] == ["vllm", "serve", "example"]
        for key, value in {
            "node-rank": rank,
            "master-addr": "llm",
            "master-port": 29500,
            "nnodes": n,
            "pipeline-parallel-size": n,
            "tensor-parallel-size": 2,
            "distributed-executor-backend": "mp",
        }.items():
            assert args[args.index("--" + key) + 1] == str(value)
        assert ("--headless" in args) == bool(rank)
        assert ("exec" in c["readinessProbe"]) == bool(rank)
        assert c["resources"]["limits"]["nvidia.com/gpu"] == 2
        assert pod["metadata"]["labels"]["rank"] == str(rank)


def test_actual_cli():
    result = cli("render", "--config", "examples/two.yaml")
    assert len(list(yaml.safe_load_all(result.stdout))) == 3
    assert cli("deploy").returncode
    assert cli("deploy", "--live", "--target", "kubernetes").returncode


def test_partial_create():
    k = Kubernetes("ctx", "ns")
    k.call = Mock(side_effect=["", "", RuntimeError("create"), ""])
    with pytest.raises(RuntimeError, match="create"):
        build(Config("m", 2)).run(k)
    k.call.assert_called_with(
        "delete",
        "pod/" + k.name + "-0",
        "service/" + k.name,
        "--ignore-not-found",
        "--wait=false",
    )
    k.stop()
    assert k.call.call_count == 4


def test_readiness():
    k = Kubernetes("ctx", "ns")
    k.count = 2
    pod = {
        "metadata": {"name": "a"},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
    }
    other = {"metadata": {"name": "b"}, "status": {}}
    k.call = lambda *args: json.dumps({"items": [pod, other]})
    assert not k.ready()
    other["status"] = pod["status"].copy()
    assert k.ready()
    other["status"]["phase"] = "Failed"
    with pytest.raises(RuntimeError, match="exited"):
        k.ready()


def test_local():
    local = Local()
    with pytest.raises(ValueError):
        build(Config("m", 2)).run(local)
    local.process = Mock()
    local.process.poll.return_value = 1
    with pytest.raises(RuntimeError, match="exited"):
        local.ready()


def test_timeout():
    with pytest.raises(TimeoutError):
        Local().wait_ready(0)


def test_shutdown_escalation(monkeypatch):
    import subprocess

    from llm_runtime import deploy

    local = Local()
    process = local.process = Mock(pid=123)
    process.wait.side_effect = [subprocess.TimeoutExpired("engine", 15), 0]
    kill = Mock()
    monkeypatch.setattr(deploy.os, "killpg", kill, raising=False)
    monkeypatch.setattr(deploy.signal, "SIGKILL", 9, raising=False)
    local.stop()
    local.stop()
    assert [call.args for call in kill.call_args_list] == [
        (123, deploy.signal.SIGTERM),
        (123, 9),
    ]
