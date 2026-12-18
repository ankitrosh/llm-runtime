# Architecture and release audit

## V1 design comparison

Read-only review of [V1](https://github.com/ankitrosh/llm-eks-v1/tree/1b9a39969e74cfef5a97d7f081550c3d9fffa371) on Windows. extensions/registry.py and contracts.py resolve named specs through a shared context. Keep explicit failures and replace registration with keyword arguments. vllm_policy.py edits deployment choices while backends/vllm/launcher.py builds argv. Build argv once for both targets. Retain lifecycle checks from backends/external_adapter.py and let clients call the provider HTTP API directly.

The freeze and benchmark documents describe historical GPU evidence. Scheduler invocation says nothing about speed. See STATUS.md for this project’s live measurements. Attention, KV cache, sampling and collectives remain vLLM responsibilities.

## Trace one request

1. `contracts.read` safely loads YAML into immutable Config. Missing counts and ports come from defaults.py. Positive counts and distinct valid ports are checked here. YAML cannot select executable hooks.
2. `factory.load` runs only an explicitly selected trusted Python file. Underscore names stay private. The CLI takes the renderer for deployment and passes the remaining names to `factory.build`. Unknown names fail at the Python call boundary. Python callers can inject the same functions directly.
3. The factory resolves the default adapter lazily, calls model, ranks and memory with Config, and constructs Plan and Runtime. Plan checks model syntax, exact rank coverage and a finite fraction in (0, 1]. No provider I/O runs in the factory.
4. `Runtime.commands` calls the backend per rank and rejects malformed argv. `check` also requires a nonblank image and repeatable commands. CLI test checks Kubernetes resource identities offline. These checks cannot establish model compatibility or cluster validity.
5. `VLLM.command` assembles topology, memory and engine options before serializing argv once. YAML configures the deployment shape. The adapter owns mp, TP/PP mapping, flags, pod IP variable and supported versions. The scheduler is the only package module importing engine code at module load.
6. `Runtime.run` owns start → readiness → monitor and finally stop. Local owns the process group and loopback health. Kubernetes owns one headless Service and one Pod per rank, watches readiness and requests asynchronous deletion of confirmed creations. The live client sends completions directly to rank zero. The runtime never forwards prompts.

## Capability matrix

“Live” means the behavior was observed in M8–14. M15 changes were verified locally. No listed extension requires editing framework internals within the stated limits.

| Capability | User entry point | Evidence | Internal edits |
| --- | --- | --- | --- |
| Model selection | YAML model, Config.model or model(config) | CPU, live Qwen3-8B and 14B | No |
| Family change | examples/other.yaml or model hook returning another supported ID/path | CPU, live OPT-125M | No |
| Memory | memory(config) via build or examples/overrides.py | CPU, live 0.8 | No |
| Endpoints and topology | port, master_port, workers, gpus, ranks(config), commands(master, bind) | CPU custom values, live EKS DNS | No |
| Tensor parallelism | gpus per worker | CPU TP=2/3, live TP=1 | No |
| Pipeline parallelism | workers | CPU, live PP=1/2 | No |
| Context | VLLM(options={"max_model_len": 2048}) | CPU mapping, live equivalent flags | No |
| Concurrent sequences | backend.options["max_num_seqs"] = 4 | CPU mapping, live 1/4 via prior harness | No |
| Quantization | VLLM(options={"quantization": "awq"}) with compatible weights | CPU argv only | No |
| Other optimizations | options with scalar long flags or None for switches | CPU, eager execution live | No |
| Deployment | runtime.run(adapter), CLI local or kubernetes | CPU doubles, loopback, live EC2 and EKS | No |
| Kubernetes rendering | Kubernetes(..., renderer=fn) or CLI --overrides examples/staged.py | Python live, CLI offline and mocked deploy | No |
| Backend | build(config, backend=obj) or public backend in override file | Planning double and HTTP test double only | No |
| Native scheduling | examples/native.py, install TraceScheduler on each worker | Stub, live invocation and completions | No for compatible extensions |

Ranks control ordering, not arbitrary placement. Multi-node plan uses loopback placeholders. Local binds loopback. Kubernetes binds all pod interfaces and uses the Service for rendezvous. A different topology mapping needs a custom backend or deployment. The built-in renderer assumes NVIDIA resources, shared memory, HTTP /health and Python 3 for follower probes. Follower readiness alone cannot prove GPU progress.

## Extension boundaries

- A backend provides a nonempty image and pure `command(plan, rank, master, bind)` returning a nonempty list of nonempty strings without NULs. Honor the endpoints and rank. Optional `verify_local()` and `pod_ip_env` cover installation and pod IP injection. FakeBackend in tests/test_contracts.py is a test double.
- Adapter options accept long names without leading dashes. Underscores normalize to hyphens. Use strings or numbers for single values and None for a bare flag. Explicit values replace smoke defaults. Generated topology, memory and endpoint flags are reserved. The adapter does not parse all vLLM aliases, multiple-value arguments or model constraints. Use trusted code and avoid secrets in printed commands. Unsupported engine options can still fail at launch.
- The renderer receives (runtime, name). Delegate to deploy.render and keep its names, run labels, selector and rank semantics. The CLI consumes renderer separately from build. For Python use `Kubernetes(context, namespace, renderer=renderer)`. A custom deployment implements start(runtime), wait_ready(timeout), monitor() and idempotent stop(). For a different resource layout supply a separate deployment.
- A kubectl timeout can follow a successful server-side create. Inspect both Pods and Services by run label. Unconfirmed objects are never assumed owned. A failed delete leaves confirmed names available for explicit retry. Kubernetes request_timeout defaults to 15 seconds plus 10 seconds subprocess allowance. Startup defaults to 600 seconds plus in-flight checks. Stop does not wait for deletion. Restart is explicit.
- Native integration is version pinned. See [serve](https://docs.vllm.ai/en/v0.11.2/cli/serve/), [headless](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/entrypoints/cli/serve.py) and [scheduler](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/sched/scheduler.py). Custom architectures require backend support or native registration. A Python hook cannot replace arbitrary GPU kernels.

## Simplicity and release decision

The factory has no registry or infrastructure logic. Framework hook defaults, counts, ports and startup timeout live in defaults.py. Backend selection is resolved in the factory. Provider optimizations belong in vllm.py. The adapter keeps the smoke preset for existing callers. The old benchmark patched generated strings because the preset had no per-setting override. Staged rendering now requests four sequences directly. AWS is absent from the package and dependencies.

No unused production module or V1 launcher hierarchy was found. The remaining hardcoded local process, HTTP and Kubernetes policies are adapter assumptions. Keep them out of the generic runtime. The Dockerfile must independently pin its base image. Check that pin when updating the adapter. Avoid a plugin registry, a second vLLM schema or a cloud abstraction. Consider separating Kubernetes code only if the adapter grows. Ownership reconciliation after uncertain creates and durable failover would require separate designs.

Suitable for an internal release candidate. Before a public 1.0, decide license and package metadata, review the source distribution and tracked file set, confirm supported Python versions in hosted CI, and smoke the final packaged adapter and CLI on authorized hardware. Existing live measurements predate the latest CLI and adapter changes.

## M15 repository inventory

Tracked and untracked source files, excluding generated and ignored artifacts. Counts are physical Python lines. The nonblank count excludes blanks and comment-only lines and includes docstrings.

```text
.dockerignore
.github/
    workflows/
        offline.yml
.gitignore
AGENTS.md
ARCHITECTURE.md
AWS_VALIDATION.md
HANDOFF.md
README.md
STATUS.md
benchmarks/
    qwen3-14b-eks.csv
ci.py
config.yaml
examples/
    Dockerfile
    native.py
    other.yaml
    overrides.py
    small.yaml
    staged.py
    staged.yaml
    two.yaml
pyproject.toml
src/
    llm_runtime/
        __init__.py
        cli.py
        contracts.py
        defaults.py
        deploy.py
        factory.py
        runtime.py
        scheduler.py
        vllm.py
tests/
    test_contracts.py
    test_deploy.py
    test_native.py
```

| Module | Nonblank, noncomment | Physical |
| --- | ---: | ---: |
| `__init__.py` | 3 | 4 |
| `cli.py` | 58 | 67 |
| `contracts.py` | 64 | 83 |
| `defaults.py` | 12 | 19 |
| `deploy.py` | 196 | 215 |
| `factory.py` | 29 | 37 |
| `runtime.py` | 35 | 42 |
| `scheduler.py` | 18 | 25 |
| `vllm.py` | 55 | 64 |
| Total | 470 | 556 |
