# AWS validation notes

The single-host run on 2026-12-18 used a one-time approval. Obtain fresh approval for any new run. See [STATUS.md](STATUS.md) for results.

## Incremental budget

Linux On-Demand in us-east-2, shared tenancy, no AMI fee. AWS Price List returned $1.212/h for g5.2xlarge and $0.08/GiB-month for standard gp3 (USE2-EBS:VolumeUsage.gp3). Assume 120 GiB for OS, libraries, staging and scratch, 730 hours/month, one public IPv4 and equal lifetimes.

| Route | Hourly estimate | Two hours |
| --- | ---: | ---: |
| Direct EC2 | $1.212 + $0.0132 disk + $0.005 IP | $2.46 |
| New standard-support EKS with the same node | EC2 + $0.10 control plane | $2.66 |

EKS is a lower bound. Add cluster setup and deletion time, any additional nodes, logging, registry, endpoints, load balancing and cross-AZ or outbound traffic. A retained standard control plane alone costs about $73/month. Avoid a NAT gateway for this test. At illustrative rates of $0.045/hour and $0.045/GB, 30 GB through one adds $1.44 over two hours before IP charges. Excludes tax, discounts and existing resources. Recheck [EC2](https://instances.usage.ai/aws/ec2/g5.2xlarge/), [EBS](https://aws.amazon.com/ebs/pricing/), [VPC](https://aws.amazon.com/vpc/pricing/) and [EKS](https://aws.amazon.com/eks/pricing/) before approval.

## Run checklist

- [ ] Get approval for one direct EC2 run, weight staging, access method and exact teardown scope. Propose a $3 target and two-hour maximum including setup. Assign an owner and expiration alarm with an approved termination fallback. A budget alert cannot enforce a cap.
- [ ] Verify STS identity, Ohio region, 8 free G/VT vCPUs and current offerings. Pick one of 2a/2b/2c with capacity. Recheck subnet routing. Prefer a dedicated no-ingress group, outbound HTTPS and loopback API. Confirm Session Manager access, agent, client plugin and managed role first. The December run used separately approved temporary EC2 Instance Connect access on port 22 from one /32. Keep a login session open throughout the benchmark to avoid shared-memory cleanup on logout. IAM changes need separate approval.
- [ ] Use Linux amd64 with NVIDIA driver, encrypted delete-on-termination gp3 and no paid software. Set instance-initiated shutdown to terminate and verify an independent poweroff timer well before the deadline. Verify A10G and free memory with `nvidia-smi`, disk space, Python 3.12, CUDA availability in torch, and free ports 8000/29500. Install this checkout with dev extras and vllm==0.11.2 in the same isolated environment as the vllm executable. Run pip check and import TraceScheduler. Avoid exposing the service to other users.
- [ ] Stage the [Qwen3-8B snapshot](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) including tokenizer, config, index and all referenced shards. Check hashes. The [index](https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json) reports 15.26 GiB of tensors. From the [config](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json), BF16 KV costs 2 × 36 × 8 × 128 × 2 bytes/token. At 40,960 tokens that adds 5.625 GiB, exceeding the 20.12 GiB target together with weights. At 2,048 it adds 0.281 GiB. The single-GPU probe sampled 20,475 MiB at peak.
- [ ] Run `RUN_GPU=1 LOCAL_MODEL=/models/Qwen3-8B python -m pytest -q -s tests/test_native.py::test_native_live` from the checkout. Require a pass, scheduler marker after the request, nonempty completion for the expected model and clean process exit. Record versions, peak VRAM and startup time. Eager mode and one sequence are smoke settings. Benchmark separately with matched settings.
- [ ] Within approved scope terminate the tagged test instance, verify volume and IP release, remove temporary resources and recheck inventory and delayed billing. Stopping leaves EBS charges. Preserve pre-existing resources.

## Worker image follow-up

Direct EC2 can run the Python test without Docker. For EKS, verify Buildx lists linux/amd64 and build with `docker buildx build --platform linux/amd64 --load -f examples/Dockerfile -t llm-runtime-trace:0.11.2 .`. Prefer a native amd64 builder. Allow space for the 43.2 GB worker image and intermediate layers. Check both Docker and containerd storage paths. The validation host used the temporary NVMe drive for both. Check the image architecture and import the scheduler with an explicit `python3` entrypoint. The Dockerfile installs the package only. It omits tests and weights. The rendered pod overrides the upstream serve entrypoint. Arrange an accessible image and a read-only model mount plus local model path for offline serving. Default manifests mount only shared memory and a Hub ID may trigger downloads. The test-only context limits do not apply to normal deployments.

## Two-node EKS validation

The December 18 run used an isolated EKS 1.35 cluster and two On-Demand g5.xlarge workers in one Ohio zone. Each had one A10G and 160 GiB encrypted delete-on-termination gp3 at 350 MiB/s. The pair consumes the full 8 G/VT vCPU quota. Estimate $2.18/hour with both nodes, standard control plane, public addresses and disks, plus cluster-only time. Confirm current quota, capacity, price, expiry, admin address and approval before repeating.

- Use a private node endpoint and restrict public API access to the approved administrator address. Use dedicated cluster and worker roles and the EKS NVIDIA AL2023 AMI with the NVIDIA device plugin. Check that each node advertises exactly one GPU. No external load balancer is needed.
- Stage verified weights under the same dedicated directory on both nodes. Mount the directory and trusted runtime ConfigMap using [the staged renderer](examples/staged.py). The vLLM image index digest was `sha256:2c908d5a84ed251b6a17d179f42d06df1aff353007779ac5eecd8a0ea3fe9331`. Check DNS, rank logs, readiness, completion usage and scheduler invocation. The 8B and OPT probes used one sequence. OPT also used the 0.8 memory override.
- For [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18), use BF16, PP=2, TP=1, 2,048-token context, eager execution, 0.9 memory fraction and **four** sequences. Start fresh servers for default and native scheduling. The historical harness edited generated arguments. Now set `backend.options["max_num_seqs"] = 4` before planning, as in examples/staged.py. For exact network parity set OMP_NUM_THREADS=1, NCCL_SOCKET_IFNAME=eth0, GLOO_SOCKET_IFNAME=eth0 and NCCL_IB_DISABLE=1 in the renderer after verifying interfaces.
- Run the [pinned V1 streaming benchmark](https://github.com/ankitrosh/llm-eks-v1/blob/1b9a39969e74cfef5a97d7f081550c3d9fffa371/scripts/v3_3_benchmark_gateway.py) inside rank zero with the URL port changed from 8080 to 8000. Each run used one warm-up and two batches each at concurrency 1, 2 and 4. See [batch results](benchmarks/qwen3-14b-eks.csv). This direct API path bypasses the old gateway. The [historical 55.19 tok/s reference](https://github.com/ankitrosh/llm-eks-v1/blob/1b9a39969e74cfef5a97d7f081550c3d9fffa371/docs/BENCHMARK.md) has no verified original log. Avoid inferring a speedup.
- On an isolated run only, exercise startup failure and worker loss after readiness. Confirm cleanup by label before an explicit restart. API timeouts can leave create results uncertain. Inspect the label before retrying. The successful retry used `Kubernetes(..., request_timeout=45)`. This bounds individual kubectl requests separately from startup.
- Capture results, remove workload resources and verify the namespace. Delete only the approved worker group, then cluster, run template and temporary roles. Verify instance, disk, network interface, security group and IAM cleanup. The runtime owns its Pods and Service only.

## Future comparison

Compare direct vanilla vLLM, llm-runtime defaults and llm-runtime with TraceScheduler. Use the same pinned engine, hardware, weights, flags (except scheduler selection), direct endpoint, requests, warmup and concurrency schedule. Capture resolved commands, raw batch wall times, token counts, failures and per-request latencies across repeated runs. The two historical repeats compare only the two runtime configurations and establish no speedup.

## Direct EC2 benchmark commands

Use [vllm bench serve](https://docs.vllm.ai/en/v0.11.2/cli/bench/serve/) from a second terminal with the exact served model identifier and tokenizer available.

```sh
vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 --model Qwen/Qwen3-8B --dataset-name random --random-input-len 128 --random-output-len 32 --num-prompts 50
```

For the single-A10G comparison use a staged model directory in place of the Hub ID in both terminals. With the same installed project and vLLM environment, run once without the scheduler and repeat with TRACE=1. Stop the first server before starting the second.

```sh
LOCAL_MODEL=/models/Qwen3-8B HF_HUB_OFFLINE=1 TRACE=0 python - <<'PYTHON'
import os
from llm_runtime import Config, build
from llm_runtime.deploy import Local
from llm_runtime.factory import load

hooks = load("examples/native.py") if os.environ["TRACE"] == "1" else {}
runtime = build(Config(os.environ["LOCAL_MODEL"]), **hooks)
runtime.backend.smoke_test = True
runtime.run(Local())
PYTHON
```

Warm up each server with the same completion. Append `--max-concurrency 1 --seed 42` to the benchmark command above. Keep the login session active while the workers share memory.

Compare successful request counts, output tokens per second and time to first token after warmup on identical hardware and inputs. Invocation alone establishes no speedup. Custom architectures need backend support or native model registration. Attention, KV cache, collectives and sampling remain engine responsibilities.
