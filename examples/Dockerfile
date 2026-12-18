FROM vllm/vllm-openai:v0.11.2
COPY pyproject.toml /opt/runtime/
COPY src /opt/runtime/src
RUN python -m pip install --no-deps /opt/runtime && python -c "from llm_runtime.scheduler import TraceScheduler"
