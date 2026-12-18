"""Provider-independent checks for partial replacements."""

import pytest

from llm_runtime import Config, build, defaults
from llm_runtime.deploy import manifests, render
from llm_runtime.runtime import check


class RecordingBackend:
    """Test double only. No engine or provider imports."""

    image = "double"

    def __init__(self):
        self.calls = []

    def command(self, plan, rank, master, bind):
        self.calls.append(
            (
                plan.model,
                rank,
                plan.memory,
                master,
                bind,
                plan.config.port,
                plan.config.master_port,
            )
        )
        return [
            "run",
            f"{rank}@{master}",
            plan.model,
            f"{bind}:{plan.config.port}",
            str(plan.memory),
        ]


def annotated(runtime, name):
    for doc in render(runtime, name):
        doc["metadata"]["labels"]["team"] = "demo"
        yield doc


@pytest.mark.parametrize(
    "case", ["default", "model", "memory", "ranks", "backend", "renderer", "combined"]
)
@pytest.mark.parametrize("workers,gpus", [(1, 2), (3, 1)])
def test_contract(case, workers, gpus):
    config = Config("source", workers, gpus, 9100, 29210)
    backend = RecordingBackend()
    options = {
        "model": lambda c: "selected",
        "memory": lambda c: 0.62,
        "ranks": lambda c: tuple(reversed(range(c.workers))),
        "backend": backend,
    }
    hooks = (
        options
        if case == "combined"
        else {k: v for k, v in options.items() if k == case}
    )
    renderer = annotated if case in ("renderer", "combined") else render
    runtime = build(config, **hooks)
    model = "selected" if "model" in hooks else config.model
    memory = 0.62 if "memory" in hooks else defaults.memory(config)
    ranks = list(range(workers))
    if "ranks" in hooks:
        ranks.reverse()
    assert runtime.plan.config is config
    assert (runtime.plan.model, runtime.plan.memory) == (model, memory)
    assert list(check(runtime)) == ranks
    expected = runtime.commands("demo", "0.0.0.0")
    backend.calls.clear()
    docs = manifests(runtime, "demo", renderer)
    pods = [d for d in docs if d["kind"] == "Pod"]
    assert len(pods) == workers
    for pod in pods:
        rank = int(pod["metadata"]["labels"]["rank"])
        engine = pod["spec"]["containers"][0]
        assert engine["command"] == expected[rank]
        assert engine["image"] == runtime.backend.image
    if renderer is annotated:
        assert all(d["metadata"]["labels"]["team"] == "demo" for d in docs)
    if "backend" in hooks:
        assert backend.calls == [
            (model, r, memory, "demo", "0.0.0.0", 9100, 29210) for r in ranks
        ]
