"""Native example. Imported only by the pinned vLLM engine."""

import os
from importlib.metadata import version
from pathlib import Path

from .vllm import SUPPORTED_VERSIONS, VERSION

if version("vllm") not in SUPPORTED_VERSIONS:
    raise RuntimeError(f"TraceScheduler requires vllm=={VERSION}")

from vllm.v1.core.sched.scheduler import Scheduler


class TraceScheduler(Scheduler):
    recorded = False

    def schedule(self):
        result = super().schedule()
        if not self.recorded and result.total_num_scheduled_tokens > 0:
            print("TraceScheduler scheduled tokens", flush=True)
            if marker := os.environ.get("LLM_RUNTIME_MARKER"):
                Path(marker).touch()
            self.recorded = True
        return result
