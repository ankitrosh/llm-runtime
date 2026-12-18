import subprocess
import sys

import pytest
import yaml

from llm_runtime import Config, build, read


def test_exception():
    with pytest.raises(ZeroDivisionError):
        build(Config("x"), memory=lambda c: 1 / 0)


@pytest.mark.parametrize(
    "code,message",
    [
        ("typo=1", "typo"),
        (
            "def model(c): raise RuntimeError('selection failed')",
            "selection failed",
        ),
        ("raise RuntimeError('broken')", "broken"),
        ("memory=3", "callable"),
        ("renderer=None", "callable"),
        (
            "def renderer(runtime, name): raise RuntimeError('render failed')",
            "render failed",
        ),
    ],
)
def test_explicit(cli, tmp_path, code, message):
    path = tmp_path / "custom.py"
    path.write_text(code)
    result = cli("test", "--overrides", str(path))
    assert result.returncode and message in result.stderr


def test_safe(tmp_path):

    path = tmp_path / "config"
    path.write_text("!!python/object:foo {}")
    with pytest.raises(yaml.YAMLError):
        read(path)


def test_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, llm_runtime; assert 'vllm' not in sys.modules and 'llm_runtime.vllm' not in sys.modules",
        ],
        check=True,
    )


def test_no_fallback():
    with pytest.raises(TypeError, match="backend"):
        build(Config("m"), backend=None)
