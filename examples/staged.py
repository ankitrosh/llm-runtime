"""Mount a pre-staged directory and trusted Python package on every worker."""

from llm_runtime.deploy import render as _render
from llm_runtime.vllm import VLLM as _VLLM

backend = _VLLM(
    options={"max_model_len": 2048, "max_num_seqs": 4, "enforce_eager": None}
)
backend.scheduler = "llm_runtime.scheduler.TraceScheduler"


def renderer(runtime, name, *, directory="/srv/models", package="runtime"):
    """Keep the default Service and Pods. The caller supplies trusted mount sources."""
    for doc in _render(runtime, name):
        if doc["kind"] == "Pod":
            spec = doc["spec"]
            engine = spec["containers"][0]
            spec["volumes"].extend(
                [
                    {
                        "name": "weights",
                        "hostPath": {"path": directory, "type": "Directory"},
                    },
                    {"name": "runtime", "configMap": {"name": package}},
                ]
            )
            engine["volumeMounts"].extend(
                [
                    {"name": "weights", "mountPath": "/models", "readOnly": True},
                    {
                        "name": "runtime",
                        "mountPath": "/opt/runtime/llm_runtime",
                        "readOnly": True,
                    },
                ]
            )
            engine["env"].extend(
                [
                    {"name": "PYTHONPATH", "value": "/opt/runtime"},
                    {"name": "HF_HUB_OFFLINE", "value": "1"},
                    {"name": "VLLM_NO_USAGE_STATS", "value": "1"},
                ]
            )
        yield doc
