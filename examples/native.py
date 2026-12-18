from llm_runtime.vllm import VLLM as _VLLM

backend = _VLLM()
backend.scheduler = "llm_runtime.scheduler.TraceScheduler"
backend.image = "llm-runtime-trace:0.11.2"
