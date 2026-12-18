import subprocess
import sys

import pytest


@pytest.fixture
def cli():
    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "llm_runtime.cli", *args],
            check=False,
            capture_output=True,
            text=True,
        )

    return cli
