VERSION = "0.11.2"


class VLLM:
    pod_ip_env = "VLLM_HOST_IP"

    def verify_local(self):
        from importlib.metadata import version

        if version("vllm") != VERSION:
            raise RuntimeError(f"install vllm=={VERSION} in the active environment")

    image = f"vllm/vllm-openai:v{VERSION}"
    scheduler = None

    def command(self, plan, rank, master, bind):
        c = plan.config
        args = [
            "vllm",
            "serve",
            plan.model,
            "--distributed-executor-backend",
            "mp",
            "--tensor-parallel-size",
            str(c.gpus),
            "--pipeline-parallel-size",
            str(c.workers),
            "--nnodes",
            str(c.workers),
            "--node-rank",
            str(rank),
            "--master-addr",
            master,
            "--master-port",
            str(c.master_port),
            "--gpu-memory-utilization",
            str(plan.memory),
        ]
        if self.scheduler:
            args.extend(["--scheduler-cls", self.scheduler])
        if rank:
            return args + ["--headless"]
        return args + ["--host", bind, "--port", str(c.port)]
