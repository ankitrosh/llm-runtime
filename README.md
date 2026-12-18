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

## 3. Test an adapter from an installed wheel

In a new directory, save this trusted file as `overrides.py`.

```python
def model(config):
    return "demo/selected"
```

Use the same checks for the defaults and your override. No repository tests or GPU are required.

```sh
printf 'model: demo/original\nworkers: 2\n' > config.yaml
llm-runtime test
llm-runtime test --overrides overrides.py
llm-runtime render --overrides overrides.py
```

Config and Plan check identifiers, endpoints, rank coverage and memory bounds. The CLI runs `check` for a nonblank image and repeatable, valid argv, then `manifests` for resource names, labels and leader routing. These checks cannot tell whether an engine flag implements your intent. Add an assertion for the behavior you own. For this vLLM example, check the model in every worker command.

```python
from llm_runtime import build, read
from llm_runtime.deploy import manifests
from llm_runtime.runtime import check
from overrides import model

runtime = build(read("config.yaml"), model=model)
check(runtime)
docs = manifests(runtime, "demo")
for pod in (d for d in docs if d["kind"] == "Pod"):
    assert pod["spec"]["containers"][0]["command"][:3] == [
        "vllm",
        "serve",
        "demo/selected",
    ]
```

To replace the backend, export `backend` from the same file or pass `backend=your_backend` to `build`. Provide an image and a deterministic `command(plan, rank, master, bind)` returning a nonempty list of nonempty strings. Honor the resolved plan and endpoints. Replace the vLLM assertion with your own command semantics. For a custom renderer, pass it as the third argument to `manifests`. See the [recording test double](tests/test_contracts.py) and [adapter options](ARCHITECTURE.md).

From a checkout, run one group with `python -m pytest -q tests/test_memory.py` or substitute any module under `tests/`. The [vLLM tests](tests/test_vllm.py) cover flag translation and the [live test](tests/test_live.py) is opt-in. Use your real config and the same trusted override file when deploying.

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
RUN_GPU=1 LOCAL_MODEL=/models/Qwen3-8B python -m pytest -q tests/test_live.py
```

For a packaged worker, build [the image](examples/Dockerfile) and preload it or select an accessible tag in [native.py](examples/native.py). Append `--overrides examples/native.py` to both render and deploy. Look for `TraceScheduler scheduled tokens` after a request.

Alternatively, [staged.py](examples/staged.py) mounts verified weights from a dedicated `/srv/models` on each node and trusted package files from a `runtime` ConfigMap. Restrict write access to both. Use only on nodes where host mounts are allowed. The following checks are offline.

```sh
llm-runtime test --config examples/staged.yaml --overrides examples/staged.py
llm-runtime render --config examples/staged.yaml --overrides examples/staged.py
```

Use those same flags for Kubernetes deployment after staging. See [validation and benchmark commands](AWS_VALIDATION.md) and [measured results](STATUS.md).
