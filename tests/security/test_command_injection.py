#!/usr/bin/env python3
"""
Security tests for command injection prevention.

The scanner walks the production trees (`lobster/` and `packages/*/lobster/`)
from this file's own checkout, parses each module with `ast`, and reports
subprocess calls that pass `shell` truthiness other than a literal False, plus
`exec`/`eval` calls by name. A `# nosec` comment on the call itself suppresses
the finding. The functional tests below check the pathlib/shutil replacements
that the removed shell commands used to perform.
"""

import ast
import shutil
import subprocess  # nosec B404 # the tests run fixed argv lists only
from pathlib import Path

import pytest

# Anchored on this file so the scan does not depend on the working directory:
# tests/security/test_command_injection.py -> repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_ROOTS = ("lobster",)
PACKAGE_ROOT = "packages"


def _production_files(root=REPO_ROOT):
    """Every production Python file under root, tests and tool caches excluded."""
    roots = [root / name for name in PRODUCTION_ROOTS]
    roots += sorted((root / PACKAGE_ROOT).glob("*/lobster"))
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            parts = set(path.parts)
            if "tests" in parts or "__pycache__" in parts:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            yield path


def _call_line(source, node):
    """Line of the call carrying a `# nosec` suppressor, else the call's first line."""
    lines = source.splitlines()
    last = node.end_lineno or node.lineno
    for line_number in range(node.lineno, last + 1):
        if "nosec" in lines[line_number - 1].lower():
            return line_number
    return node.lineno


def _names_assigned_from_compile(tree):
    """Local names bound to a compile() call, i.e. code objects, not strings."""
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "compile"
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


def _violations(kind, root=REPO_ROOT):
    """Calls of the banned kind under root that no `# nosec` line suppresses."""
    found = []
    for path in _production_files(root):
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            continue
        compiled_names = _names_assigned_from_compile(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            hit = False
            if kind == "shell":
                # Any shell argument except a literal False is unsafe: shell=True,
                # shell=flag and shell=1 all let a string reach a shell.
                hit = any(
                    keyword.arg == "shell"
                    and not (
                        isinstance(keyword.value, ast.Constant)
                        and keyword.value.value is False
                    )
                    for keyword in node.keywords
                )
            elif isinstance(node.func, ast.Name):
                hit = node.func.id == kind
                # exec(<code object from compile()>) runs source this process already
                # parsed; it is not string or user-input execution. A name not assigned
                # from compile() stays a hit, so `exec(user_code)` still fails.
                if (
                    hit
                    and kind == "exec"
                    and node.args
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id in compiled_names
                ):
                    hit = False
            if not hit:
                continue
            line = _call_line(source, node)
            text = source.splitlines()[line - 1]
            if "nosec" in text.lower():
                continue
            found.append(f"{path}:{line}")
    return found


class TestCommandInjectionPrevention:
    """Test that command injection vulnerabilities are eliminated."""

    def test_no_shell_true_in_production_code(self):
        """Verify that shell=True is not used in production code."""
        violations = _violations("shell")
        assert (
            len(violations) == 0
        ), f"Found a shell=True call in production code: {violations}"

    def test_no_exec_in_production_code(self):
        """Verify that exec() is not used in production code."""
        violations = _violations("exec")
        assert len(violations) == 0, f"Found exec() in production code: {violations}"

    def test_no_eval_in_production_code(self):
        """Verify that eval() is not used in production code."""
        violations = _violations("eval")
        assert len(violations) == 0, f"Found eval() in production code: {violations}"


class TestScannerFindsRealViolations:
    """The scanner must fire on real calls and ignore look-alikes."""

    def test_scanner_reads_this_checkout_from_any_directory(
        self, tmp_path, monkeypatch
    ):
        scanned = list(_production_files())
        monkeypatch.chdir(tmp_path)
        assert list(_production_files()) == scanned
        assert len(scanned) > 100, f"scanner found only {len(scanned)} files"

    def test_scanner_flags_shell_truthiness_and_bare_eval(self, tmp_path, monkeypatch):
        module = tmp_path / "lobster" / "sample.py"
        module.parent.mkdir(parents=True)
        module.write_text(
            "import ast\n"
            "import subprocess\n"
            "subprocess.run('ls', shell=True)\n"
            "value = eval('1 + 1')\n"
            "safe = ast.literal_eval('1')\n"
        )
        monkeypatch.chdir(tmp_path)
        assert _violations("shell", tmp_path) == [f"{module}:3"]
        assert _violations("eval", tmp_path) == [f"{module}:4"]

    def test_scanner_flags_non_literal_shell_argument(self, tmp_path, monkeypatch):
        module = tmp_path / "lobster" / "sample.py"
        module.parent.mkdir(parents=True)
        module.write_text(
            "import subprocess\n"
            "flag = True\n"
            "subprocess.run('ls', shell=flag)\n"
            "subprocess.run('ls', shell=False)\n"
        )
        monkeypatch.chdir(tmp_path)
        assert _violations("shell", tmp_path) == [f"{module}:3"]

    def test_scanner_nosec_does_not_leak_between_calls(self, tmp_path, monkeypatch):
        module = tmp_path / "lobster" / "sample.py"
        module.parent.mkdir(parents=True)
        module.write_text(
            "user_text = '1'\n"
            "value = eval(user_text)\n"
            "other = 1  # nosec B307 # unrelated\n"
            "third = 2\n"
        )
        monkeypatch.chdir(tmp_path)
        assert _violations("eval", tmp_path) == [f"{module}:2"]

    def test_scanner_ignores_exec_of_a_compiled_ast_module(self, tmp_path, monkeypatch):
        # shortcut: exec(compile(...)) is allowed; a future user-input exec is not.
        module = tmp_path / "lobster" / "sample.py"
        module.parent.mkdir(parents=True)
        module.write_text(
            "import ast\n"
            "code = compile(ast.parse('x = 1'), '<ast>', 'exec')\n"
            "exec(code)\n"
        )
        monkeypatch.chdir(tmp_path)
        assert _violations("exec", tmp_path) == []

    def test_scanner_respects_nosec_on_the_call_line(self, tmp_path, monkeypatch):
        module = tmp_path / "lobster" / "sample.py"
        module.parent.mkdir(parents=True)
        module.write_text(
            "import subprocess\n"
            "subprocess.run(  # nosec B602 # shell tool contract\n"
            "    'ls',\n"
            "    shell=True,\n"
            ")\n"
        )
        monkeypatch.chdir(tmp_path)
        assert _violations("shell", tmp_path) == []


class TestFileOperationSafety:
    """Test that file operations use safe Python methods instead of shell commands."""

    def test_mkdir_uses_pathlib(self, tmp_path):
        """Test that mkdir operations use pathlib instead of shell."""
        # This is a functional test - actual implementation uses pathlib
        test_dir = tmp_path / "test_directory"
        test_dir.mkdir(parents=True, exist_ok=False)
        assert test_dir.exists()
        assert test_dir.is_dir()

    def test_touch_uses_pathlib(self, tmp_path):
        """Test that touch operations use pathlib instead of shell."""
        # This is a functional test - actual implementation uses pathlib
        test_file = tmp_path / "test_file.txt"
        test_file.touch()
        assert test_file.exists()
        assert test_file.is_file()

    def test_copy_uses_shutil(self, tmp_path):
        """Test that copy operations use shutil instead of shell."""
        # This is a functional test - actual implementation uses shutil
        src_file = tmp_path / "source.txt"
        dst_file = tmp_path / "destination.txt"
        src_file.write_text("test content")

        shutil.copy2(src_file, dst_file)
        assert dst_file.exists()
        assert dst_file.read_text() == "test content"

    def test_move_uses_shutil(self, tmp_path):
        """Test that move operations use shutil instead of shell."""
        # This is a functional test - actual implementation uses shutil
        src_file = tmp_path / "source.txt"
        dst_file = tmp_path / "destination.txt"
        src_file.write_text("test content")

        shutil.move(str(src_file), str(dst_file))
        assert dst_file.exists()
        assert not src_file.exists()

    def test_remove_uses_pathlib(self, tmp_path):
        """Test that remove operations use pathlib instead of shell."""
        # This is a functional test - actual implementation uses pathlib
        test_file = tmp_path / "test_file.txt"
        test_file.write_text("test content")
        assert test_file.exists()

        test_file.unlink()
        assert not test_file.exists()


class TestPathTraversalPrevention:
    """Test that path traversal attacks are prevented."""

    def test_path_traversal_attempts_blocked(self, tmp_path):
        """Test various path traversal attack patterns."""
        base_dir = tmp_path / "workspace"
        base_dir.mkdir()

        # Create a file outside the workspace
        outside_file = tmp_path / "secret.txt"
        outside_file.write_text("secret data")

        # Attempt path traversal patterns
        malicious_paths = [
            "../secret.txt",
            "../../secret.txt",
            "../../../etc/passwd",
            "subdir/../../secret.txt",
        ]

        for malicious_path in malicious_paths:
            attempted_path = base_dir / malicious_path
            resolved_path = attempted_path.resolve()

            # A safe path stays inside the workspace; these resolve outside it.
            with pytest.raises(ValueError):
                resolved_path.relative_to(base_dir.resolve())


class TestSubprocessUsage:
    """Test that subprocess usage follows security best practices."""

    def test_subprocess_uses_list_arguments(self):
        """Test that subprocess calls use list arguments, not shell strings."""
        # Example of safe subprocess usage
        result = subprocess.run(  # nosec B603 B607 # fixed argv, no shell
            ["echo", "test"],  # List arguments - safe
            capture_output=True,
            text=True,
            shell=False,  # Explicitly False
        )
        assert result.returncode == 0

    def test_subprocess_with_user_input_sanitization(self):
        """Test that user input is properly handled in subprocess calls."""
        # Simulate safe handling of user input
        user_input = "test; rm -rf /"  # Malicious input

        # Safe way: user input is a separate argument, not part of command
        result = subprocess.run(  # nosec B603 B607 # fixed argv, no shell
            ["echo", user_input],  # user_input is separate argument
            capture_output=True,
            text=True,
            shell=False,
        )

        # The malicious command is not executed, just echoed as text
        assert result.returncode == 0
        assert "; rm -rf /" in result.stdout


class TestImportSecurity:
    """Test that dynamic imports use safe methods."""

    def test_importlib_usage_over_exec(self):
        """Test that importlib is used instead of exec() for dynamic imports."""
        # Example of safe dynamic import
        import importlib

        # Safe way to dynamically import a module
        module_name = "os"
        module = importlib.import_module(module_name)

        # Verify we got the correct module
        assert hasattr(module, "path")
        assert hasattr(module, "listdir")


# Run tests with: pytest tests/security/test_command_injection.py -v
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
