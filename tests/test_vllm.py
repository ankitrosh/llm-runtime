import pytest

from llm_runtime import Config, build
from llm_runtime.deploy import render
from llm_runtime.runtime import check


@pytest.mark.parametrize("n", [1, 2, 3])
def test_render(n):
    r = build(Config("example", n, 2, port=9012, master_port=29223))
    service, *pods = render(r)
    assert service["spec"]["publishNotReadyAddresses"]
    assert len(pods) == n
    for rank, pod in enumerate(pods):
        c = pod["spec"]["containers"][0]
        args = c["command"]
        assert args[:3] == ["vllm", "serve", "example"]
        for key, value in {
            "node-rank": rank,
            "master-addr": "llm",
            "master-port": 29223,
            "nnodes": n,
            "pipeline-parallel-size": n,
            "tensor-parallel-size": 2,
            "distributed-executor-backend": "mp",
        }.items():
            assert args[args.index("--" + key) + 1] == str(value)
        assert ("--headless" in args) == bool(rank)
        assert ("exec" in c["readinessProbe"]) == bool(rank)
        if rank:
            assert c["readinessProbe"]["exec"]["command"][0] == "python3"
        assert c["resources"]["limits"]["nvidia.com/gpu"] == 2
        assert pod["metadata"]["labels"]["rank"] == str(rank)


def test_override_delegation_and_endpoints():
    from llm_runtime import defaults

    config = Config("m", workers=2, gpus=3, port=9001, master_port=29999)
    seen = []

    def reversed_ranks(c):
        seen.append(c)
        return defaults.ranks(c)[::-1]

    runtime = build(config, ranks=reversed_ranks)
    commands = runtime.commands("leader", "0.0.0.0")
    assert seen == [config]
    assert list(commands) == [1, 0]
    assert commands == build(config).commands("leader", "0.0.0.0")
    for args in commands.values():
        assert args[args.index("--master-port") + 1] == "29999"
        assert args[args.index("--master-addr") + 1] == "leader"
    assert commands[0][-4:] == ["--host", "0.0.0.0", "--port", "9001"]


def test_adapter_options_override_smoke_only():
    from llm_runtime.vllm import VLLM

    backend = VLLM(
        options={
            "max_num_seqs": 4,
            "max-model-len": 1024,
            "quantization": "awq",
            "disable-log-stats": None,
        }
    )
    backend.smoke_test = True
    for args in check(build(Config("m", 2), backend=backend)).values():
        for key, value in [
            ("--max-num-seqs", "4"),
            ("--max-model-len", "1024"),
            ("--quantization", "awq"),
        ]:
            assert args.count(key) == 1
            assert args[args.index(key) + 1] == value
        assert "--enforce-eager" in args and "--disable-log-stats" in args
    assert "--quantization" not in build(Config("m")).commands()[0]


@pytest.mark.parametrize(
    "key",
    [
        "port",
        "node_rank",
        "tensor-parallel-size",
        "gpu_memory_utilization",
        "--invalid",
    ],
)
def test_option_conflicts(key):
    from llm_runtime.vllm import VLLM

    with pytest.raises(ValueError, match="option"):
        check(build(Config("m"), backend=VLLM(options={key: 1})))


def test_duplicate_options():
    from llm_runtime.vllm import VLLM

    backend = VLLM(options={"max_num_seqs": 4, "max-num-seqs": 2})
    backend.smoke_test = True
    with pytest.raises(ValueError, match="max-num-seqs"):
        build(Config("m"), backend=backend).commands()


@pytest.mark.parametrize("via_cli", [False, True], ids=["python", "cli"])
def test_resolved_model_reaches_all_workers(via_cli, cli, tmp_path):
    import json
    from unittest.mock import Mock

    import yaml

    from llm_runtime import defaults
    from llm_runtime.deploy import manifests

    c = Config("source/base", workers=3, gpus=2, port=9011, master_port=29201)
    if via_cli:
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump(vars(c)))
        path = tmp_path / "hooks.py"
        path.write_text("""
from pathlib import Path as _Path
from llm_runtime import Config as _Config
def model(c):
    assert c == _Config("source/base",3,2,9011,29201)
    with _Path(__file__).with_suffix(".calls").open("a") as f:
        f.write("x")
    return "resolved/target"
""")
        flags = ["--config", str(config), "--overrides", str(path)]
        plan = cli("plan", *flags)
        rendered = cli("render", *flags)
        assert plan.returncode == rendered.returncode == 0, (
            plan.stderr,
            rendered.stderr,
        )
        assert path.with_suffix(".calls").read_text() == "xx"
        commands = {int(k): v for k, v in json.loads(plan.stdout).items()}
        docs = list(yaml.safe_load_all(rendered.stdout))
    else:
        hook = Mock(return_value="resolved/target")
        runtime = build(c, model=hook)
        assert runtime.plan.model == "resolved/target"
        commands = check(runtime)
        docs = manifests(runtime, "llm")
        hook.assert_called_once_with(c)
    pods = {
        int(p["metadata"]["labels"]["rank"]): p["spec"]["containers"][0]["command"]
        for p in docs
        if p["kind"] == "Pod"
    }
    assert list(commands) == list(pods) == list(range(c.workers))
    for group in (commands, pods):
        for rank, args in group.items():
            assert args[:3] == ["vllm", "serve", "resolved/target"]
            assert c.model not in args
            assert args[args.index("--node-rank") + 1] == str(rank)
            assert args[args.index("--gpu-memory-utilization") + 1] == str(
                defaults.memory(c)
            )


def test_memory_translation():
    for argv in check(build(Config("demo", workers=2), memory=lambda c: 0.67)).values():
        assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.67"
