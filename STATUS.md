# Current state

0.1.0 release candidate at `8a7e66e`. [Hosted CI](https://github.com/ankitrosh/llm-runtime/actions/runs/50279290932) passed on Python 3.12 and 3.13, each with 74 passes and one GPU skip. macOS Python 3.13 matched both in the checkout and with the installed wheel. License undecided.

## Local modular contract pass after eab3623

Python 3.13 on macOS passed 112 tests with one opt-in GPU skip. Each module runs independently. The suite tolerates changes to the root model, worker count, default memory and master port. Bypassing the resolved model fails both Python and CLI propagation tests. Readiness now requires Running plus Ready=True. Runtime records deployment and cleanup failures separately. These changes have local evidence only. The hosted and GPU results refer to earlier code.

## Release candidate GPU smoke, 2026-12-18

The installed CLI deployed to a fresh EKS 1.35 cluster with two g5.xlarge workers. The pinned vLLM 0.11.2+cu129 image loaded Python modules extracted from the verified wheel via ConfigMap. Both models used eager mode, 2,048 tokens and one sequence. Each returned 16 completion tokens, logged TraceScheduler invocation and exposed only rank zero through the Service.

| Model | Workers | CLI launch to ready | Shutdown |
| --- | ---: | ---: | --- |
| Qwen3-8B | 1 | 126.8 s | SIGTERM, exit 143 |
| Qwen3-14B | 2 | 124.0 s | Deleted rank one after completion, CLI diagnosed worker exit and exited 2 |

Both runs left zero Pods or Services under their run labels. Distributed logs confirmed PP ranks 0 and 1 on separate nodes, world size 2 and 13.7641 GiB per GPU for model loading. These were smoke checks with staged weights and cached images. No new throughput benchmark or custom Docker build was performed.

The approved run lasted about 36 minutes including teardown. Both instances terminated. At 11:27 UTC, checks found no remaining run volumes, cluster, Auto Scaling group, cluster network interfaces or security group, launch template, instance profile or temporary roles. Estimated infrastructure cost $0.60–0.90 before tax, billing unverified. Fresh authorization is required for further live work.

## Historical EKS benchmark

EKS 1.35, two g5.xlarge A10Gs, one zone, staged weights and trusted runtime package, vLLM 0.11.2+cu129. Single-node OPT-125M with 0.8 memory override and Qwen3-8B both returned text and invoked TraceScheduler. OPT answered the arithmetic prompt incorrectly. Two-node Qwen3-14B BF16 used PP=2, TP=1. Rank logs confirmed world size 2 and 13.76 GiB model allocation per GPU.

[V1 streaming workload](benchmarks/qwen3-14b-eks.csv), direct API, two repeats at each concurrency, 143 input and 64 generated tokens per measured request. Median aggregate output tokens/s and median time to first token in ms.

| Concurrency | Default tok/s | Trace tok/s | Default TTFT | Trace TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15.225 | 15.245 | 111.00 | 110.55 |
| 2 | 28.885 | 28.995 | 171.65 | 171.05 |
| 4 | 55.980 | 56.070 | 290.65 | 286.40 |

These are exact midpoints of the two rounded CSV values per cell. Rounding alone can shift each midpoint by up to 0.005 tok/s or 0.05 ms relative to the original unrounded median. Batch wall times are unavailable. No speedup established. Historical gateway figure 55.19 tok/s unverified. A Kubernetes timeout interrupted baseline engine log capture. Both benchmark summaries and trace rank logs were inspected. A timed-out create left no resources. Explicit retry with 45-second API timeout passed. Injected rank failure during startup and live rank loss both triggered cleanup. One explicit fresh deployment returned the same completion in a run that reached readiness in 106.7 s. No automatic failover or in-flight replay.

## Direct EC2 and local checks

Earlier g5.2xlarge Qwen3-8B native smoke and offline amd64 container passed. Default/TraceScheduler 27.37/27.44 tok/s over 50 prompts each. A persistent login avoided earlier shared-memory errors. Linux GPU suite then passed 41/41. M14 macOS CI passed 42 CPU tests, one GPU skip, both contracts, planning and rendering. The worker image was tested on temporary storage only.

## AWS

Profile llm-runtime in us-east-2. Earlier single-GPU run fully removed (~$0.37–0.48 estimated). Pre-existing resources untouched.

EKS teardown verified at 09:58 UTC on December 18. Both GPUs launched 09:23:38, entered shutdown 09:45:55 and terminated. Cluster deletion confirmed 09:54:23. No run resources remain in the audited inventory. Estimated EKS run ~$0.85–1.08, billing unverified.
