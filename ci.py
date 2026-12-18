"""Run from the checkout after installing .[dev]. No network or GPU needed."""

import subprocess
import sys

for module, args in [
    ("ruff", "check ."),
    ("ruff", "format --check ."),
    ("pytest", "-q"),
    ("llm_runtime.cli", "test"),
    ("llm_runtime.cli", "test --overrides examples/overrides.py"),
    (
        "llm_runtime.cli",
        "test --config examples/staged.yaml --overrides examples/staged.py",
    ),
    ("llm_runtime.cli", "plan"),
    ("llm_runtime.cli", "plan --config examples/small.yaml"),
    ("llm_runtime.cli", "plan --config examples/other.yaml"),
    (
        "llm_runtime.cli",
        "render --config examples/two.yaml --overrides examples/native.py",
    ),
]:
    print(module, args, flush=True)
    subprocess.run(
        [sys.executable, "-m", module, *args.split()],
        check=True,
        stdout=subprocess.DEVNULL if args.startswith(("plan", "render")) else None,
    )
