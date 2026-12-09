import subprocess
import sys

import pytest


@pytest.mark.parametrize("args", [[], ["--help"]])
def test_cli_describes_the_project(args: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "in_context_harness_rl.cli", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    output = result.stdout
    assert "in-context-harness-rl" in output
    assert "In-context reinforcement learning" in output
