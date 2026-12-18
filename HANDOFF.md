# Resume llm-runtime

M15 release audit snapshot from 2026-12-18 UTC. Use the current working tree over this snapshot if they differ. The repository is standalone on main. The M15 changes build on 11cc94b. Check git status and the latest commit before resuming. No image or package release was made.

## Start here

1. Read AGENTS.md, STATUS.md, README.md, ARCHITECTURE.md and AWS_VALIDATION.md. Preserve existing edits. Leave llm-eks-v1 and hybrid-moe untouched.
2. Run the following from the repository root. Git diff omits new untracked files, so inspect those separately.

```sh
git status --short --untracked-files=all
git diff --check
git diff --stat
.venv/bin/python ci.py
```

The Mac has Python 3.13.9 and an editable dev install. Recreate a missing environment with Python 3.12 or 3.13 and install `-e ".[dev]"`. The POSIX lifecycle test needs a loopback socket. The Codex sandbox required escalation for that test. Do not force RUN_GPU on the Mac.

3. Check the latest user request before starting new work. Continue autonomously on local tasks, communicate concise progress and update this file in place before context exhaustion. Keep STATUS.md short. Do not commit, push or launch infrastructure just to resume.

## What is finished

- M1–6 cover the original architecture and offline contracts. Trace config → contracts.read → factory.build → Runtime.commands → vLLM adapter. Defaults and explicit trusted Python overrides remain editable. YAML cannot import code. The alternate backend is a test double. Local SIGTERM cleanup is covered by a real subprocess test.
- M7 covered AWS and local discovery. M8–10 covered a single A10G, matched default and native benchmarks and an offline amd64 Docker completion. Native and container versions are pinned separately. The CPU suite passed on Linux and macOS. The then-current Linux GPU run passed 41 tests. M14 Mac CI passed 42 with one GPU skip. See STATUS.md for the later M15 CPU run.
- M11–14 covered EKS, distributed Qwen3-14B, the V1 benchmark workload and failure handling. L1 model selection worked across Qwen sizes, with different resource settings. L2 OPT-125M generated text but got the arithmetic wrong. L3 memory delegation and the staged renderer worked. L4 TraceScheduler ran inside the engine. The smoke test asserts invocation and completion integrity, not model quality.
- No custom transformer math, MoE, CPU offloading, AWS coupling in the inference core, or additional project dependency was introduced. vLLM owns scheduling internals, attention, sampling, KV and collectives. Keep changes small and adapter-first.

## Evidence and reproduction

See STATUS.md for headline results, AWS_VALIDATION.md for model and image revisions and the pinned V1 script, and benchmarks/qwen3-14b-eks.csv for all twelve measured batches. Rates are rounded per batch. Summary medians were computed before rounding. The archived V1 gateway rate is an unverified historical reference. Direct requests inside rank zero bypassed the gateway. Two repeats cannot establish superiority.

- The single-node host used Ubuntu 24.04, Python 3.12.3, NVIDIA 620.70.10, torch 2.9.0+cu128 and vLLM 0.11.2. Installation also constrained transformers to 4.57.3, setuptools below 81, numpy below 2.3 and openai below 2. Keep the login session open. Two earlier worker launches failed with shared-memory errors. The cause remains unconfirmed.
- The temporary EKS 1.35 managed group used AL2023 NVIDIA and device plugin v0.17.1. It ran the upstream amd64 vLLM image and mounted the runtime via ConfigMap, rather than publishing the custom image. Staging downloaded public model files to each node, checking LFS SHA-256. Qwen3-8B and 14B revisions are in AWS_VALIDATION.md. OPT-125M used 27dcfa74d334bc871f3234de431e71c6eeba5dd6. No model weights were copied to the Mac.
- Use the README staged example as a base. The historical two-worker renderer changed the value after `--max-num-seqs` from 1 to 4 on both commands and set OMP_NUM_THREADS=1, NCCL_SOCKET_IFNAME=eth0, GLOO_SOCKET_IFNAME=eth0 and NCCL_IB_DISABLE=1. Confirm network interface names on a new cluster. Model paths were /models/opt-125m, /models/qwen3-8b and /models/qwen3-14b. The probe posted a temperature-zero completion for “Two plus two is” with max_tokens=16, checked model, usage and text, then checked the leader log for native invocation. Baseline and TraceScheduler each served 14 streaming requests plus warm-up and the probe.
- One Kubernetes request timeout affected end-of-run baseline log copying. Another interrupted a create. A label query found zero leftovers before explicit retry with request_timeout=45. Keep the default 15-second deadline separate from startup timeout. The framework never retries creation blindly.
- Startup test used disposable worker commands with rank 1 exiting 17 while rank 0 slept. In a separate healthy deployment rank 1 was deleted after a successful completion. Both triggered cleanup, verified by label. An explicit new deployment became ready in 106.7 seconds and returned identical text. This is restart evidence only. No automatic failover, request replay or uninterrupted availability was tested.

## Operational boundary

Both temporary runs ended. December approvals were scoped to those runs only. No timer, monitoring job or cloud work needs to continue. Maintain read-only discovery using profile llm-runtime and us-east-2. Require new explicit approvals for paid work, IAM changes, destructive actions, downloads and pushes per AGENTS.md. Keep credentials, kubeconfigs, private keys and account identifiers outside the repo. AWS MCP was reached via a temporary Cursor-configured proxy. Verify current tool availability before relying on it.

The final inventory found zero EKS clusters, Auto Scaling groups, launch templates, run roles, run network interfaces, EIPs or unattached disks. Pre-existing storage, IAM and networking were preserved. No V1 resources were cleaned up. The two runs together were estimated at about $1.22–1.56 before taxes or discounts. Billing has not been reconciled. Do not attribute pre-existing storage costs to these runs.

## M15 release review

Read ARCHITECTURE.md for the inventory, extension mechanisms and known limits. Use `VLLM(options={"max_num_seqs": 4})` instead of editing generated arguments. The staged example exports `renderer` (previously `staged`) so the existing CLI can use it. Update direct imports accordingly. In Python, pass the renderer to Kubernetes separately from build. Keep examples/staged.yaml and examples/staged.py together. The wheel contains library and CLI only.

Fresh wheel and CPU checks supersede the previous clean-install follow-up. Ambiguous create, failed cleanup, shutdown retry and adapter isolation have regression coverage. No M15 cloud, GPU or image build was performed. The audit covers the project files, including .dockerignore, examples/staged.py, examples/staged.yaml, AWS_VALIDATION.md, HANDOFF.md and the benchmark CSV. Check git status before any future publication. No approval to publish is implied.

Next decisions are license, distribution metadata and a stable public API. Hosted CI and final GPU smoke verification remain outstanding. Consider a reproducible driver recording raw batch wall times only if needed. No automatic failover or broader architecture change was approved.
