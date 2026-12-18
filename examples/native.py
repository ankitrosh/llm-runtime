from llm_runtime.vllm import VERSION as _VERSION
from llm_runtime.vllm import VLLM as _VLLM

backend = _VLLM()
backend.scheduler = "llm_runtime.scheduler.TraceScheduler"
backend.image = f"llm-runtime-trace:{_VERSION}"
