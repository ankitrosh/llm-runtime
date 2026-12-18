# Current state

M1-6 complete offline. Standalone main. See ARCHITECTURE.md for the V1 audit and README.md for contracts, CLI and deployment. Windows Python 3.13.5 passed editable and clean installs. Latest python ci.py passed Ruff lint and format, 37 CPU tests, both contract runs, three model plans and two-worker rendering. One opt-in GPU test skipped. Linux hosted CI and macOS pending verification.

## Resume on MacBook Air

From the clone with Python 3.12 or 3.13 run:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python ci.py
llm-runtime plan --overrides examples/overrides.py
```

Use the Mac for CPU development. Virtual environments are machine-specific. Keep credentials outside the checkout.

## AWS validation pending explicit authorization

1. Agree on budget, region, GPU availability and teardown ownership before creating resources. No AWS resources provisioned here.
2. On Linux GPU validate pinned vLLM 0.11.2 with staged weights. Run the README native smoke test and verify generated tokens and scheduler invocation. Only a stub ran locally.
3. Build and verify the worker image. On EKS test one and two pods, GPU allocation, DNS rendezvous, readiness and API completions. Historical V1 Qwen3-14B BF16 on two A10Gs with PP=2 and TP=1 is an unverified comparison target here.
4. Benchmark matched workloads, test partial startup failure and shutdown, verify resource deletion and check for residual charges. No live GPU, container, cluster or benchmark evidence yet.
