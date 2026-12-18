# llm-runtime
Use Python 3.12+ in an activated virtual environment.

```sh
python -m pip install -e ".[dev]"
llm-runtime plan
llm-runtime plan --config examples/small.yaml
llm-runtime plan --config examples/other.yaml
llm-runtime plan --overrides examples/overrides.py
```

These commands print argv without loading models. Swap Qwen3-14B for Qwen3-8B or OPT by changing only model. Read config.yaml, contracts.read, defaults, factory.build, Runtime.commands and vllm.VLLM.command in order. The trusted Python example delegates to defaults.memory and changes only the GPU memory fraction. Prefix imports and helpers with underscore. YAML never selects code.

## Reuse the checks

```sh
llm-runtime test
llm-runtime test --overrides examples/overrides.py
llm-runtime render --config examples/two.yaml
python ci.py
```

```python
from llm_runtime import Config, build
from llm_runtime.runtime import check

runtime = build(Config("Qwen/Qwen3-8B"), memory=lambda config: 0.75)
commands = check(runtime)
assert runtime.plan.memory == 0.75
```

The same checks run for each CLI action. They validate model arguments, ports, complete contiguous ranks, memory fraction, image and deterministic nonempty argv. Add assertions about your intended changes as in tests/test_contracts.py. Hooks take Config and inherit omitted functions from defaults.py. Public names in a trusted override file become keyword arguments to build. Exceptions propagate to Python callers. Keep credentials out of config, arguments, hooks and exceptions.

To substitute an engine, pass backend=your_object. Implement contracts.Backend with an image string and pure command(plan, rank, master, bind) returning an argument list including the executable. Honor the rank and endpoints. Optional verify_local() checks installed dependencies and pod_ip_env names the variable for pod IP injection. See FakeBackend in tests for a planning-only double. The supplied deployment adapters expect HTTP GET /health on rank zero. Other protocols can provide start(runtime), wait_ready(timeout), monitor() and idempotent stop() to runtime.run. The runtime always calls stop, including after partial startup.

## Live operations

Only run these commands on authorized infrastructure. Live runs can download weights and incur costs. Use an isolated trusted network and namespace. The API has no authentication here. Keep model access credentials outside the manifests. Verify model fit, backend compatibility and free ports first.

On a supported Linux GPU machine activate a Python 3.12 environment with the project and vllm==0.11.2 installed together. One local node can use multiple GPUs. Set gpus per worker for tensor parallelism. workers sets pipeline parallelism and the number of Kubernetes pods. Both default to one. port defaults to 8000 and master_port to 29500. Multi-worker plan output illustrates argv on loopback. Use render for actual pod networking.

```sh
llm-runtime deploy --live --config examples/small.yaml
```

The local process logs to the terminal. After readiness send requests to http://127.0.0.1:8000/v1/completions. Ctrl+C terminates the process group. No daemon or automatic retry runs. Restart explicitly after diagnosing failures.

For Kubernetes use kubectl with permissions to create and delete Services and Pods and list Pods. Requires NVIDIA GPU resources, pod DNS, unrestricted communication among workers, Python in worker images and sufficient shared memory. Pods may share a host. The headless Service publishes rank zero before readiness so rendezvous can start. Worker readiness combines a running container with a successful leader health request. It cannot independently prove GPU progress. Use the printed run label and explicit context and namespace in a second terminal.

```sh
llm-runtime deploy --live --target kubernetes --context "$CTX" --namespace "$NS" --config examples/two.yaml --timeout 900
kubectl --context "$CTX" -n "$NS" get pods -l "run=$RUN"
kubectl --context "$CTX" -n "$NS" logs "$RUN-0"
kubectl --context "$CTX" -n "$NS" port-forward "pod/$RUN-0" 8000:8000
```

Set RUN to the printed name without run=. Check pod events for unschedulable GPUs or image errors, then rank logs for model access, memory and rendezvous failures. Startup polls until timeout (600 seconds by default plus in-flight checks). Failure, lost readiness or Ctrl+C requests deletion of resources confirmed created. Deletion is asynchronous. Inspect the run label after interrupted API calls, forced exit or cleanup errors and remove any verified leftovers. Capture logs before teardown.

## Native scheduler and measurement

The [pinned serving CLI](https://docs.vllm.ai/en/v0.11.2/cli/serve/), [headless path](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/entrypoints/cli/serve.py) and [scheduler](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py) define this example. TraceScheduler delegates scheduling and records its first nonempty decision. Install this package on every worker. For Kubernetes build from the repository root and preload the tagged image on every eligible node or set backend.image in examples/native.py to an accessible build.

```sh
docker build -f examples/Dockerfile -t llm-runtime-trace:0.11.2 .
llm-runtime render --config examples/two.yaml --overrides examples/native.py
```

Add --overrides examples/native.py to deploy to select it. After a request look for "TraceScheduler scheduled tokens" in engine logs. Missing module errors indicate a worker installation problem. The local opt-in test requires a staged compatible model directory, idle ports and a GPU. It checks a fresh marker and generated tokens.

```sh
RUN_GPU=1 LOCAL_MODEL=/models/Qwen3-8B python -m pytest tests/test_native.py -q
```

Use [vllm bench serve](https://docs.vllm.ai/en/v0.11.2/cli/bench/serve/) from a second terminal with the exact served model identifier and tokenizer available.

```sh
vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 --model Qwen/Qwen3-8B --dataset-name random --random-input-len 128 --random-output-len 32 --num-prompts 50
```

Compare successful request counts, output tokens per second and time to first token after warmup on identical hardware and inputs. Invocation alone establishes no speedup. Custom architectures need backend support or native model registration. Attention, KV cache, collectives and sampling remain engine responsibilities.
