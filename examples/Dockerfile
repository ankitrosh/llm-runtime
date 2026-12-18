FROM vllm/vllm-openai:v0.11.2
COPY pyproject.toml README.md /opt/runtime/
COPY src /opt/runtime/src
RUN python3 -m pip install --no-deps /opt/runtime && python3 -c "from llm_runtime.scheduler import TraceScheduler"
