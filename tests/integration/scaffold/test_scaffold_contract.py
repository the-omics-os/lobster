"""
Contract test compliance: generated plugin's tests pass out of the box.

This test scaffolds a plugin, installs it, and verifies its own contract tests pass
without any manual edits.

Mark: slow (runs subprocess pytest)
"""

import subprocess  # nosec B404 # the test runs fixed commands
import sys

import pytest

from lobster.scaffold import scaffold_agent


@pytest.mark.slow
@pytest.mark.integration
class TestScaffoldContractCompliance:

    @pytest.mark.parametrize("children", [[], ["contract_child_expert"]])
    def test_generated_contract_tests_pass(self, tmp_path, children):
        """Generated plugin's contract tests must pass out of the box."""
        pkg_dir = scaffold_agent(
            name="contract_test_expert",
            display_name="Contract Test Expert",
            description="Validates contract tests pass",
            tier="free",
            children=children,
            output_dir=tmp_path,
        )

        try:
            # Install the generated package
            subprocess.run(  # nosec B603, B607 # fixed argument list, no shell; the tool is looked up on PATH by design
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    sys.executable,
                    "--no-deps",
                    "--no-build-isolation",
                    "--offline",
                    "-e",
                    str(pkg_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            # Run the generated plugin's own contract tests in subprocess
            result = subprocess.run(  # nosec B603 # fixed argument list, no shell
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    str(pkg_dir / "tests"),
                    "-v",
                    "-m",
                    "contract",
                ],
                capture_output=True,
                text=True,
                cwd=str(pkg_dir),
            )
            assert (
                result.returncode == 0
            ), f"Contract tests failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"

        finally:
            # Cleanup: uninstall
            subprocess.run(  # nosec B603, B607 # fixed argument list, no shell; the tool is looked up on PATH by design
                [
                    "uv",
                    "pip",
                    "uninstall",
                    "--python",
                    sys.executable,
                    "lobster-contract-test",
                ],
                capture_output=True,
            )
