import json
import os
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
        if rank:
            assert c["readinessProbe"]["exec"]["command"][0] == "python3"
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
        "metadata": {"name": k.name + "-0", "labels": {"run": k.name, "rank": "0"}},
        "status": {"conditions": [{"type": "Ready", "status": "True"}]},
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


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_cli_sigterm_stops_local_server(tmp_path):
    """Run a real foreground CLI with a CPU-only HTTP test double."""

    import signal
    import socket
    import subprocess
    import sys
    import time

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = tmp_path / "config.yaml"
    config.write_text(f"model: demo\nport: {port}\n")
    server = tmp_path / "server.py"
    server.write_text("""
import os
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

with HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler) as http:
    print(os.getpid(), flush=True)
    http.serve_forever()
""")
    overrides = tmp_path / "overrides.py"
    overrides.write_text("""
import sys as _sys
from pathlib import Path as _Path

class _FakeBackend:
    image = "test-double"
    def command(self, plan, rank, master, bind):
        return [_sys.executable, str(_Path(__file__).with_name("server.py")), str(plan.config.port)]

backend = _FakeBackend()
""")
    log = tmp_path / "stdout"
    with log.open("w") as output:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "llm_runtime.cli",
                "deploy",
                "--live",
                "--config",
                config,
                "--overrides",
                overrides,
                "--timeout",
                "8",
            ],
            stdout=output,
        )
        try:
            deadline = time.monotonic() + 12
            while "Ready." not in log.read_text():
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            pid = int(log.read_text().splitlines()[0])
            proc.terminate()
            assert proc.wait(timeout=20) == 128 + signal.SIGTERM
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=25)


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
    import subprocess

    k = Kubernetes("ctx", "ns")
    timeout = subprocess.TimeoutExpired("kubectl", 25)
    k.call = Mock(side_effect=[""] * confirmed + [timeout, ""])
    with pytest.raises(RuntimeError, match=f"Inspect run={k.name}") as error:
        build(Config("m")).run(k)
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
        build(Config("m")).run(k)
    assert str(error.value.__context__) == "poll"
    assert len(k.created) == 2
    k.stop()
    k.stop()
    assert k.call.call_count == 5
    assert k.call.call_args_list[-1] == k.call.call_args_list[-2]
    assert not k.created


def test_local_stop_retains_handle_on_failure(monkeypatch):
    from llm_runtime import deploy

    local = Local()
    process = local.process = Mock(pid=123)
    kill = Mock(side_effect=[PermissionError(), ProcessLookupError()])
    monkeypatch.setattr(deploy.os, "killpg", kill, raising=False)
    with pytest.raises(PermissionError):
        local.stop()
    assert local.process is process
    local.stop()
    local.stop()
    assert kill.call_count == 2
    process.wait.assert_called_once_with(timeout=5)


def test_staged_cli(monkeypatch):
    import sys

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


def test_incomplete_renderer_fails_before_create():
    adapter = Kubernetes("ctx", "ns", renderer=lambda runtime, name: [])
    adapter.call = Mock()
    with pytest.raises(ValueError, match="missing resources"):
        build(Config("m")).run(adapter)
    adapter.call.assert_not_called()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_occupied_endpoint():
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread
    from urllib.request import urlopen

    class Healthy(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Healthy) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        local = Local()
        backend = Mock(
            command=Mock(
                return_value=[sys.executable, "-c", "import time; time.sleep(30)"]
            )
        )
        try:
            with pytest.raises(RuntimeError, match=str(server.server_port)):
                local.start(
                    build(Config("demo", port=server.server_port), backend=backend)
                )
                assert not local.ready()
            assert local.process is None
            with urlopen(f"http://127.0.0.1:{server.server_port}/health") as response:
                assert response.status == 200
        finally:
            local.stop()
            local.stop()
            server.shutdown()
            thread.join()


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
        pod["status"] = {"conditions": [{"type": "Ready", "status": "True"}]}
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
    import subprocess
    import sys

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
