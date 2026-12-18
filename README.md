# llm-runtime

Plan a vLLM server, change one function and run the same checks locally or before Kubernetes deployment. Clients call the engine directly.

## 1. Change a model without a GPU

Use Python 3.12+ in a virtual environment. Run from the repository root or an extracted source distribution.

```sh
python -m pip install -e ".[dev]"
llm-runtime plan
llm-runtime test
llm-runtime plan --config examples/small.yaml
llm-runtime plan --config examples/other.yaml
python ci.py
```

The default [config](config.yaml) selects Qwen3-14B. Change only `model` for Qwen3-8B or OPT-125M. Model fit still depends on hardware. A wheel includes the library and CLI. Outside the checkout supply your own YAML with `--config`, or copy the example files. The default path is `./config.yaml`.

## 2. Override one function

[examples/overrides.py](examples/overrides.py) delegates to [defaults.py](src/llm_runtime/defaults.py) and reduces the GPU memory fraction from 0.9 to 0.8.

```python
from llm_runtime import defaults as _defaults


def memory(config):
    return round(_defaults.memory(config) - 0.1, 2)
```

```sh
llm-runtime plan --overrides examples/overrides.py
llm-runtime test --overrides examples/overrides.py
python -m pytest -q tests/test_contracts.py
```

The CLI executes explicitly selected **trusted Python**. Prefix helpers and imports with an underscore. Public names select `model`, `ranks`, `memory`, `backend` or the Kubernetes `renderer`. YAML never selects code. Keep secrets out of inputs, arguments, manifests and errors.

The CLI test checks offline contracts and manifest structure. Assert your intended change too.

```python
from llm_runtime import Config, build
from llm_runtime.runtime import check
from llm_runtime.vllm import VLLM

backend = VLLM(
    options={"max_model_len": 2048, "max_num_seqs": 4, "enforce_eager": None}
)
runtime = build(Config("Qwen/Qwen3-8B"), memory=lambda config: 0.8, backend=backend)
assert runtime.plan.memory == 0.8
argv = check(runtime)[0]
assert argv[argv.index("--max-num-seqs") + 1] == "4"
```

## 3. Replace the backend

To replace the engine, pass an object with `image` and a deterministic `command(plan, rank, master, bind)` returning a nonempty list of nonempty argument strings. Honor the rank and endpoints. Pass it as `build(config, backend=your_backend)` and run `check(runtime)`, or export `backend` from a trusted override file and run `llm-runtime test --overrides examples/overrides.py` after adding it there. See the [test double](tests/test_contracts.py) and [capability matrix](ARCHITECTURE.md).

## 4. Deploy on authorized infrastructure

Live runs can download models and incur charges. Use a trusted network. The API here has no authentication. On Linux with a supported GPU, install `vllm==0.11.2` alongside this project in a Python 3.12 environment. Check model fit and free ports first. The default workload and the same workload with a trusted override run separately.

```sh
llm-runtime deploy --live
# Stop the first server before running this command.
llm-runtime deploy --live --overrides examples/overrides.py
```

Local execution supports one worker. Check `http://127.0.0.1:8000/health` and send requests to `/v1/completions`. Use Ctrl+C or SIGTERM to stop. For one A10G use the bounded smoke settings below. Normal serving inherits engine context limits.

For Kubernetes, provide GPU resources, worker connectivity, DNS, Python 3 in images and kubectl access to create/delete Pods and Services and list Pods. Verify the rendered output before deploying.

```sh
llm-runtime render --config examples/two.yaml
llm-runtime deploy --live --target kubernetes --context "$CTX" --namespace "$NS" --config examples/two.yaml --timeout 900
```

From another terminal set RUN to the printed label value, then use `kubectl --context "$CTX" -n "$NS" logs "$RUN-0"` or `kubectl --context "$CTX" -n "$NS" port-forward "pod/$RUN-0" 8000:8000`. Cleanup is asynchronous. Inspect Pods and Services with `-l "run=$RUN"` after failures or interruptions before explicitly restarting.

## 5. Try a native scheduler

[TraceScheduler](src/llm_runtime/scheduler.py) delegates to the pinned scheduler. Install the package on every worker. For a staged local model, the opt-in test runs one sequence in eager mode with a 2,048-token context. It requires generated text and a fresh scheduler marker.

```sh
RUN_GPU=1 LOCAL_MODEL=/models/Qwen3-8B python -m pytest -q tests/test_native.py
```

For a packaged worker, build [the image](examples/Dockerfile) and preload it or select an accessible tag in [native.py](examples/native.py). Append `--overrides examples/native.py` to both render and deploy. Look for `TraceScheduler scheduled tokens` after a request.

Alternatively, [staged.py](examples/staged.py) mounts verified weights from a dedicated `/srv/models` on each node and trusted package files from a `runtime` ConfigMap. Restrict write access to both. Use only on nodes where host mounts are allowed. The following checks are offline.

```sh
llm-runtime test --config examples/staged.yaml --overrides examples/staged.py
llm-runtime render --config examples/staged.yaml --overrides examples/staged.py
```

Use those same flags for Kubernetes deployment after staging. See [validation and benchmark commands](AWS_VALIDATION.md) and [measured results](STATUS.md).
