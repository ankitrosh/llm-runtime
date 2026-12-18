import pytest

from llm_runtime import Config


@pytest.mark.parametrize(
    "kw",
    [
        {"port": 0},
        {"port": 29002, "master_port": 29002},
        {"workers": True},
        {"gpus": -1},
        {"master_port": 65536},
    ],
)
def test_endpoints(kw):
    with pytest.raises(ValueError):
        Config("x", **kw)


@pytest.mark.parametrize("port,master", [(8100, 29000), (9200, 30100)])
def test_service_endpoints(tmp_path, port, master):
    from llm_runtime import build, read
    from llm_runtime.deploy import manifests

    path = tmp_path / "deployment.yaml"
    path.write_text(f"model: demo\nworkers: 2\nport: {port}\nmaster_port: {master}\n")
    service, leader, _ = manifests(build(read(path)), "demo")
    assert {p["name"]: p["port"] for p in service["spec"]["ports"]} == {
        "api": port,
        "master": master,
    }
    probe = leader["spec"]["containers"][0]["readinessProbe"]
    assert probe["httpGet"] == {"path": "/health", "port": port}
