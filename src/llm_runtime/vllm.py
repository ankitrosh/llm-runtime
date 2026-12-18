import re

VERSION = "0.11.2"
# The official v0.11.2 amd64 image ships a CUDA-specific wheel.
SUPPORTED_VERSIONS = (VERSION, f"{VERSION}+cu129")


class VLLM:
    pod_ip_env = "VLLM_HOST_IP"

    def __init__(self, *, options=None):
        """Extra vLLM long options. None denotes a switch without a value."""
        self.options = dict(options) if options is not None else {}

    def verify_local(self):
        from importlib.metadata import version

        if version("vllm") not in SUPPORTED_VERSIONS:
            raise RuntimeError(f"install vllm=={VERSION} in the active environment")

    image = f"vllm/vllm-openai:v{VERSION}"
    scheduler = None
    smoke_test = False

    def command(self, plan, rank, master, bind):
        c = plan.config
        fixed = {
            "distributed-executor-backend": "mp",
            "tensor-parallel-size": c.gpus,
            "pipeline-parallel-size": c.workers,
            "nnodes": c.workers,
            "node-rank": rank,
            "master-addr": master,
            "master-port": c.master_port,
            "gpu-memory-utilization": plan.memory,
        }
        if self.scheduler:
            fixed["scheduler-cls"] = self.scheduler
        options = {}
        if self.smoke_test:
            options.update(
                {"max-model-len": 2048, "max-num-seqs": 1, "enforce-eager": None}
            )
        seen = set()
        for key, value in self.options.items():
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", key):
                raise ValueError(
                    "expected a vLLM long option name without leading dashes"
                )
            if value is not None and (
                type(value) not in (int, float, str) or str(value).startswith("--")
            ):
                raise ValueError(f"expected one scalar value or None for {key}")
            name = key.replace("_", "-")
            if name in seen:
                raise ValueError(f"duplicate vLLM option: {name}")
            seen.add(name)
            if name in fixed or name in ("host", "port", "headless", "model"):
                raise ValueError(f"conflicting vLLM option: {name}")
            options[name] = value
        args = ["vllm", "serve", plan.model]
        for name, value in (fixed | options).items():
            args.append("--" + name)
            if value is not None:
                args.append(str(value))
        if rank:
            return args + ["--headless"]
        return args + ["--host", bind, "--port", str(c.port)]
