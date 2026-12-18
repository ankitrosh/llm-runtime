"""Foreground deployment adapters. No automatic restarts."""

import json
import os
import signal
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
        self.url = f"http://127.0.0.1:{runtime.plan.config.port}/health"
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
        self.process = None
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
                        "python",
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


class Kubernetes(Foreground):
    def __init__(self, context, namespace):
        if not context or not namespace:
            raise ValueError("provide --context and --namespace")
        self.prefix = [
            "kubectl",
            "--context",
            context,
            "--namespace",
            namespace,
            "--request-timeout=15s",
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
            timeout=25,
        ).stdout

    def start(self, runtime):
        docs = list(render(runtime, self.name))
        self.count = len(docs) - 1
        print(f"Run label run={self.name}", flush=True)
        for doc in docs:
            self.call("create", "-f", "-", data=json.dumps(doc))
            self.created.append(doc["kind"].lower() + "/" + doc["metadata"]["name"])

    def ready(self):
        pods = json.loads(
            self.call("get", "pods", "-l", "run=" + self.name, "-o", "json")
        )["items"]
        if len(pods) != self.count:
            raise RuntimeError("missing worker")
        ready = True
        for pod in pods:
            status = pod.get("status", {})
            if status.get("phase") in ("Failed", "Succeeded") or pod["metadata"].get(
                "deletionTimestamp"
            ):
                raise RuntimeError("worker exited: " + pod["metadata"]["name"])
            ready &= any(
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
