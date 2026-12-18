import os
import subprocess
import sys
from unittest.mock import Mock
from urllib.request import urlopen

import pytest

from llm_runtime import Config, build
from llm_runtime.deploy import Local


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

    run = build(Config("x")).run
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run(FakeDeployment())
    else:
        run(FakeDeployment())
    order = ["start", "wait_ready", "monitor"]
    assert events == order[: order.index(failure) + 1 if failure else 3] + ["stop"]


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
    import sys
    import time

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = tmp_path / "config.yaml"
    config.write_text(f"model: demo\nworkers: 1\nport: {port}\n")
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


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_occupied_endpoint():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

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
                    build(
                        Config("demo", workers=1, port=server.server_port),
                        backend=backend,
                    )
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


@pytest.mark.parametrize("failure", ["nested", "missing", "chained", "cleanup only"])
def test_failure_diagnostics(failure, monkeypatch, tmp_path, capsys):
    import importlib.metadata

    from llm_runtime import cli as entry

    config = tmp_path / "config.yaml"
    config.write_text("model: demo\nworkers: 1\n")
    monkeypatch.setattr(
        sys, "argv", ["llm-runtime", "deploy", "--live", "--config", str(config)]
    )
    local = Local()
    monkeypatch.setattr(entry, "Local", lambda: local)

    def missing(name):
        try:
            raise StopIteration
        except StopIteration:
            raise importlib.metadata.PackageNotFoundError(name)

    def start(runtime):
        if failure == "cleanup only":
            return
        try:
            raise ValueError("internal")
        except ValueError:
            raise RuntimeError("start failed")

    def stop():
        if failure in ("chained", "cleanup only"):
            try:
                raise OSError("internal")
            except OSError as cause:
                raise RuntimeError("stop failed") from cause

    if failure == "missing":
        monkeypatch.setattr(importlib.metadata, "version", missing)
        monkeypatch.setattr(
            "llm_runtime.deploy.socket.create_connection",
            Mock(side_effect=ConnectionRefusedError),
        )
    else:
        local.start = start
        local.wait_ready = Mock()
        local.monitor = Mock()
    local.stop = Mock(side_effect=stop)
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2
    local.stop.assert_called_once_with()
    error = capsys.readouterr().err
    if failure == "missing":
        assert "vllm" in error
    elif failure != "cleanup only":
        assert "start failed" in error
    if failure in ("chained", "cleanup only"):
        assert "Cleanup failed" in error and "stop failed" in error
    else:
        assert "Cleanup failed" not in error
