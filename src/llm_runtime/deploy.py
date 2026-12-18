"""Foreground deployment adapters. No automatic restarts."""

import json
import os
import signal
import socket
import subprocess
import time
from urllib.request import urlopen
from uuid import uuid4


class Foreground:
    def wait_ready(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.ready():
                return
            time.sleep(1)
        raise TimeoutError("startup timed out")

    def monitor(self):
        print("Ready. Ctrl+C to stop.", flush=True)
        while True:
            time.sleep(5)
            if not self.ready():
                raise RuntimeError("lost readiness")


class Local(Foreground):
    process = None

    def start(self, runtime):
        if runtime.plan.config.workers != 1:
            raise ValueError("local execution requires one node")
        if os.name != "posix":
            raise RuntimeError("use a Linux GPU host")
        port = runtime.plan.config.port
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                raise RuntimeError(
                    f"127.0.0.1:{port} already in use. Choose a free port."
                )
        except ConnectionRefusedError:
            pass
        self.url = f"http://127.0.0.1:{port}/health"
        if verify := getattr(runtime.backend, "verify_local", None):
            verify()
        self.process = subprocess.Popen(runtime.commands()[0], start_new_session=True)

    def ready(self):
        if self.process.poll() is not None:
            raise RuntimeError(f"server exited {self.process.returncode}")
        try:
            with urlopen(self.url, timeout=2) as response:
                return response.status == 200
        except OSError:
            return False

    def stop(self):
        p = self.process
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait(timeout=5)
        self.process = None


def render(runtime, name="llm"):
    """Headless DNS resolves the leader even before the engine is ready."""
    c = runtime.plan.config
    labels = {"run": name}
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": name, "labels": labels},
        "spec": {
            "clusterIP": "None",
            "publishNotReadyAddresses": True,
            "selector": {**labels, "rank": "0"},
            "ports": [
                {"name": "api", "port": c.port},
                {"name": "master", "port": c.master_port},
            ],
        },
    }
    yield service
    for rank, args in runtime.commands(name, "0.0.0.0").items():
        probe = {"httpGet": {"path": "/health", "port": c.port}}
        if rank:
            probe = {
                "exec": {
                    "command": [
                        "python3",
                        "-c",
                        f"import urllib.request; urllib.request.urlopen('http://{name}:{c.port}/health',timeout=2)",
                    ]
                }
            }
        container = {
            "name": "engine",
            "image": runtime.backend.image,
            "command": args,
            "env": [
                {
                    "name": env_name,
                    "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}},
                }
            ]
            if (env_name := getattr(runtime.backend, "pod_ip_env", None))
            else [],
            "resources": {"limits": {"nvidia.com/gpu": c.gpus}},
            "volumeMounts": [{"name": "shm", "mountPath": "/dev/shm"}],
            "readinessProbe": {**probe, "periodSeconds": 5, "timeoutSeconds": 4},
        }
        yield {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": f"{name}-{rank}",
                "labels": {**labels, "rank": str(rank)},
            },
            "spec": {
                "restartPolicy": "Never",
                "automountServiceAccountToken": False,
                "enableServiceLinks": False,
                "volumes": [{"name": "shm", "emptyDir": {"medium": "Memory"}}],
                "containers": [container],
            },
        }


def worker_ranks(name, count):
    return {f"{name}-{rank}": str(rank) for rank in range(count)}


def manifests(runtime, name, renderer=render):
    """Require the Service and labeled workers used by readiness and cleanup."""
    docs = list(renderer(runtime, name))
    expected = {("Service", name)}
    ranks = worker_ranks(name, runtime.plan.config.workers)
    expected.update(("Pod", pod) for pod in ranks)
    workers = {}
    selector = {}
    for doc in docs:
        meta = doc["metadata"]
        key = (doc["kind"], meta["name"])
        if key not in expected or meta.get("labels", {}).get("run") != name:
            raise ValueError(f"unexpected or mislabeled resource for run={name}")
        expected.remove(key)
        if doc["kind"] == "Service":
            selector = doc.get("spec", {}).get("selector")
        else:
            rank = ranks[meta["name"]]
            if meta["labels"].get("rank") != rank:
                raise ValueError(f"incorrect rank for {meta['name']}")
            workers[rank] = meta["labels"]
    if expected:
        raise ValueError(f"missing resources for run={name}")
    if not isinstance(selector, dict) or selector.get("run") != name:
        raise ValueError(f"Service selector must include run={name}")
    matches = {
        rank for rank, labels in workers.items() if selector.items() <= labels.items()
    }
    if matches != {"0"}:
        raise ValueError(f"Service selector must target only rank zero for run={name}")
    return docs


class Kubernetes(Foreground):
    def __init__(self, context, namespace, *, renderer=render, request_timeout=15):
        if not context or not namespace:
            raise ValueError("provide --context and --namespace")
        if type(request_timeout) is not int or request_timeout <= 0:
            raise ValueError("expected positive kubectl timeout in seconds")
        self.request_timeout = request_timeout
        self.renderer = renderer
        self.prefix = [
            "kubectl",
            "--context",
            context,
            "--namespace",
            namespace,
            f"--request-timeout={request_timeout}s",
        ]
        self.name = "llm-" + uuid4().hex[:12]
        self.created = []

    def call(self, *args, data=None):
        return subprocess.run(
            [*self.prefix, *args],
            input=data,
            text=True,
            check=True,
            stdout=subprocess.PIPE,
            timeout=self.request_timeout + 10,
        ).stdout

    def start(self, runtime):
        docs = manifests(runtime, self.name, self.renderer)
        self.count = len(docs) - 1
        print(f"Run label run={self.name}", flush=True)
        for doc in docs:
            resource = doc["kind"].lower() + "/" + doc["metadata"]["name"]
            try:
                self.call("create", "-f", "-", data=json.dumps(doc))
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    f"Unconfirmed create of {resource} ({type(exc).__name__}). "
                    f"Inspect run={self.name} on Pods and Services before retrying. "
                    "Verify ownership before deleting."
                ) from exc
            self.created.append(resource)

    def ready(self):
        pods = json.loads(
            self.call("get", "pods", "-l", "run=" + self.name, "-o", "json")
        )["items"]
        if len(pods) != self.count:
            raise RuntimeError("missing worker")
        expected = worker_ranks(self.name, self.count)
        ready = True
        for pod in pods:
            meta = pod.get("metadata", {})
            labels = meta.get("labels", {})
            rank = expected.pop(meta.get("name"), None)
            if (
                rank is None
                or labels.get("rank") != rank
                or labels.get("run") != self.name
            ):
                raise RuntimeError(
                    f"unexpected or mislabeled worker for run={self.name}"
                )
            status = pod.get("status", {})
            if status.get("phase") in ("Failed", "Succeeded") or pod["metadata"].get(
                "deletionTimestamp"
            ):
                raise RuntimeError("worker exited: " + pod["metadata"]["name"])
            ready &= status.get("phase") != "Pending" and any(
                x["type"] == "Ready" and x["status"] == "True"
                for x in status.get("conditions", [])
            )
        return ready

    def stop(self):
        if self.created:
            self.call(
                "delete", *reversed(self.created), "--ignore-not-found", "--wait=false"
            )
            self.created.clear()
