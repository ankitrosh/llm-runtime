import json
import subprocess
import sys
from unittest.mock import Mock

import pytest
import yaml

from llm_runtime import Config, build
from llm_runtime.deploy import Kubernetes, render


def test_actual_cli(cli):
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
        "metadata": {"name": k.name + "-0", "labels": {"run": k.name, "rank": "0"}},
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}],
        },
    }
    other = {
        "metadata": {"name": k.name + "-1", "labels": {"run": k.name, "rank": "1"}},
        "status": {"phase": "Pending"},
    }
    k.call = lambda *args: json.dumps({"items": [pod, other]})
    assert not k.ready()
    other["status"] = pod["status"].copy()
    assert k.ready()
    other["status"]["phase"] = "Failed"
    with pytest.raises(RuntimeError, match="exited"):
        k.ready()


def test_kubernetes_request_timeout(monkeypatch):
    run = Mock(return_value=Mock(stdout="ok"))
    monkeypatch.setattr("llm_runtime.deploy.subprocess.run", run)
    adapter = Kubernetes("ctx", "ns", request_timeout=45)
    assert adapter.call("get", "pods") == "ok"
    assert "--request-timeout=45s" in run.call_args.args[0]
    assert run.call_args.kwargs["timeout"] == 55
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="timeout"):
            Kubernetes("ctx", "ns", request_timeout=invalid)


@pytest.mark.parametrize("confirmed", [0, 1])
def test_unconfirmed_create(confirmed):

    k = Kubernetes("ctx", "ns")
    timeout = subprocess.TimeoutExpired("kubectl", 25)
    k.call = Mock(side_effect=[""] * confirmed + [timeout, ""])
    with pytest.raises(RuntimeError, match=f"Inspect run={k.name}") as error:
        build(Config("m", workers=1)).run(k)
    assert error.value.__cause__ is timeout
    if confirmed:
        k.call.assert_called_with(
            "delete", "service/" + k.name, "--ignore-not-found", "--wait=false"
        )
    k.stop()
    assert k.call.call_count == 1 + 2 * confirmed


def test_cleanup_failure_is_visible_and_retryable():
    k = Kubernetes("ctx", "ns")
    k.call = Mock(
        side_effect=["", "", RuntimeError("poll"), RuntimeError("delete"), ""]
    )
    with pytest.raises(RuntimeError, match="delete") as error:
        build(Config("m", workers=1)).run(k)
    assert "Deployment failed: poll" in str(error.value)
    assert str(error.value.__cause__) == "delete"
    assert len(k.created) == 2
    k.stop()
    k.stop()
    assert k.call.call_count == 5
    assert k.call.call_args_list[-1] == k.call.call_args_list[-2]
    assert not k.created


def test_incomplete_renderer_fails_before_create():
    adapter = Kubernetes("ctx", "ns", renderer=lambda runtime, name: [])
    adapter.call = Mock()
    with pytest.raises(ValueError, match="missing resources"):
        build(Config("m", workers=1)).run(adapter)
    adapter.call.assert_not_called()


@pytest.mark.parametrize("change", ["rank", "selector", "scope", "extra", "both"])
def test_invalid_routing(change):
    def broken(runtime, name):
        service, leader, other = render(runtime, name)
        selector = service["spec"]["selector"]
        if change == "rank":
            other["metadata"]["labels"]["rank"] = "0"
        elif change == "selector":
            selector["rank"] = "7"
        elif change == "scope":
            del selector["run"]
        elif change == "extra":
            selector["role"] = "missing"
        else:
            del selector["rank"]
        return service, leader, other

    adapter = Kubernetes("ctx", "ns", renderer=broken)
    adapter.call = Mock()
    with pytest.raises(ValueError):
        adapter.start(build(Config("m", 2)))
    adapter.call.assert_not_called()


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "substitute", "rank", "run", "terminating"]
)
def test_worker_identity(change):
    k = Kubernetes("ctx", "ns")
    k.call = Mock()
    k.start(build(Config("m", 2)))
    _, *pods = render(build(Config("m", 2)), k.name)
    for pod in pods:
        pod["status"] = {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}],
        }
    k.call = lambda *args: json.dumps({"items": pods})
    pods.reverse()
    assert k.ready()
    meta = pods[0]["metadata"]
    if change == "missing":
        pods.pop()
    elif change == "duplicate":
        pods[0] = pods[1]
    elif change == "substitute":
        meta["name"] = "foreign"
    elif change == "terminating":
        meta["deletionTimestamp"] = "now"
    else:
        meta["labels"][change] = "wrong"
    with pytest.raises(RuntimeError):
        k.ready()


def test_cli_double_failure(monkeypatch, capsys):

    from llm_runtime import cli as entry

    k = Kubernetes("ctx", "ns")
    k.call = Mock(
        side_effect=[
            "",
            subprocess.TimeoutExpired("kubectl", 25),
            RuntimeError("delete failed"),
            "",
        ]
    )
    monkeypatch.setattr(entry, "Kubernetes", lambda *args, **kwargs: k)
    monkeypatch.setattr(
        sys, "argv", ["llm-runtime", "deploy", "--live", "--target", "kubernetes"]
    )
    with pytest.raises(SystemExit):
        entry.main()
    error = capsys.readouterr().err
    assert f"Unconfirmed create of pod/{k.name}-0" in error
    assert f"Inspect run={k.name}" in error and "delete failed" in error
    assert k.created == ["service/" + k.name]
    k.stop()
    k.stop()
    assert k.call.call_count == 4
    assert k.call.call_args_list[-1] == k.call.call_args_list[-2]


@pytest.mark.parametrize(
    "phase,condition",
    [(None, "True"), ("Unknown", "True"), ("Pending", "True"), ("Running", "False")],
)
def test_stale_ready(phase, condition):
    k = Kubernetes("ctx", "ns")
    k.count = 1
    _, pod = render(build(Config("demo", workers=1)), k.name)
    status = pod["status"] = {"conditions": [{"type": "Ready", "status": condition}]}
    if phase is not None:
        status["phase"] = phase
    k.call = Mock(return_value=json.dumps({"items": [pod]}))
    assert not k.ready()
