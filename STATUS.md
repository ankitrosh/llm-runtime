# Current state

M1–6 offline, M7 discovery, M8–10 direct EC2 and container, M11–14 EKS and recovery validated on 2026-12-18. See [README](README.md) for contracts and [AWS validation](AWS_VALIDATION.md) for the setup and limits. Fresh approval required for new resources. Hosted CI remains unverified.

## M15 release audit

See [architecture, repository inventory and capability matrix](ARCHITECTURE.md). Python 3.13.9 on macOS, fresh 0.1.0 wheel and offline CLI examples verified outside the checkout. 59 CPU tests passed, one GPU skip. No live run in M15. Release candidate only. License, final package metadata, hosted CI and validation of the final changes on GPU remain open.

## EKS

EKS 1.35, two g5.xlarge A10Gs, one zone, staged weights and trusted runtime package, vLLM 0.11.2+cu129. Single-node OPT-125M with 0.8 memory override and Qwen3-8B both returned text and invoked TraceScheduler. OPT answered the arithmetic prompt incorrectly. Two-node Qwen3-14B BF16 used PP=2, TP=1. Rank logs confirmed world size 2 and 13.76 GiB model allocation per GPU.

[V1 streaming workload](benchmarks/qwen3-14b-eks.csv), direct API, two repeats at each concurrency, 143 input and 64 generated tokens per measured request. Median aggregate output tokens/s and median time to first token in ms.

| Concurrency | Default tok/s | Trace tok/s | Default TTFT | Trace TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15.23 | 15.25 | 111.0 | 110.5 |
| 2 | 28.89 | 28.99 | 171.7 | 171.1 |
| 4 | 55.98 | 56.07 | 290.7 | 286.4 |

Reported medians used unrounded measurements. The CSV contains rounded values and omits batch wall times. No speedup established. Historical gateway figure 55.19 tok/s unverified. A Kubernetes timeout interrupted baseline engine log capture. Both benchmark summaries and trace rank logs were inspected. A timed-out create left no resources. Explicit retry with 45-second API timeout passed. Injected rank failure during startup and live rank loss both triggered cleanup. One explicit fresh deployment returned the same completion in a run that reached readiness in 106.7 s. No automatic failover or in-flight replay.

## Direct EC2 and local checks

Earlier g5.2xlarge Qwen3-8B native smoke and offline amd64 container passed. Default/TraceScheduler 27.37/27.44 tok/s over 50 prompts each. A persistent login avoided earlier shared-memory errors. Linux GPU suite then passed 41/41. M14 macOS CI passed 42 CPU tests, one GPU skip, both contracts, planning and rendering. The worker image was tested on temporary storage only.

## AWS

Profile llm-runtime in us-east-2. Earlier single-GPU run fully removed (~$0.37–0.48 estimated). Pre-existing resources untouched.

EKS teardown verified at 09:58 UTC on December 18. Both GPUs launched 09:23:38, entered shutdown 09:45:55 and terminated. Cluster deletion confirmed 09:54:23. No run resources remain in the audited inventory. Estimated EKS run ~$0.85–1.08, billing unverified. See [HANDOFF.md](HANDOFF.md) for continuity.
