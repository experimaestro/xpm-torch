"""uv-cuda-sync: one environment per torch build, chosen on the node"""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from xpm_torch.cuda_sync import (
    ENVIRONMENTS_FILE,
    Environment,
    capability_pattern,
    environments_file,
    sync,
    torch_groups,
)

CU126 = "sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90".split()
CU130 = "sm_75 sm_80 sm_86 sm_90 sm_100 sm_120".split()

PYPROJECT = """
[project]
name = "demo"
version = "0"

[dependency-groups]
dev = ["pytest"]
cu126 = ["torch==2.14.1"]
cu130 = ["torch==2.14.1"]

[tool.uv]
default-groups = ["dev", "cu130"]
conflicts = [[{ extra = "a" }, { extra = "b" }], [{ group = "cu126" }, { group = "cu130" }]]
"""


def test_capability_pattern():
    assert capability_pattern(CU130) == (
        r"^(7\.[5-9]|8\.[0-9]|9\.[0-9]|10\.[0-9]|12\.[0-9])$"
    )
    assert capability_pattern(["sm_90a", "compute_90"]) == r"^(9\.[0-9])$"
    assert capability_pattern([]) is None


def test_torch_groups():
    import tomllib

    assert torch_groups(tomllib.loads(PYPROJECT)) == ("cu130", ["cu126"])


RECENT, OLD = "580.82.07", "550.54.15"


def run_test(
    test: str, tmp_path: Path, capability: str | None, driver: str = RECENT
) -> bool:
    """Runs a selection test with a fake nvidia-smi (none if capability is None)"""
    bin = tmp_path / "bin"
    bin.mkdir(exist_ok=True)
    smi = bin / "nvidia-smi"
    if capability is None:
        smi.unlink(missing_ok=True)
    else:
        smi.write_text(f"#!/bin/sh\necho '{capability}, {driver}'\n")
        smi.chmod(0o755)
    out = subprocess.run(["sh", "-c", test], env={"PATH": f"{bin}:/usr/bin:/bin"})
    return out.returncode == 0


def two_environments(tmp_path):
    return (
        Environment("cu130", tmp_path / ".venv", CU130, "13.0"),
        Environment("cu126", tmp_path / ".venv-cu126", CU126, "12.6"),
    )


@pytest.mark.parametrize(
    "capability,driver,selected",
    [
        ("6.1", RECENT, True),  # Titan Xp
        ("7.0", RECENT, True),  # V100, Titan V
        ("7.5", RECENT, False),
        ("8.6", RECENT, False),
        ("12.0", RECENT, False),  # Blackwell
        (None, RECENT, False),  # no GPU
        # Driver too old for CUDA 13
        ("8.0", OLD, True),
        ("8.0", "580.65.06", False),  # the minimum
        ("12.0", OLD, False),  # no usable environment: the default one
        # Driver too old for CUDA 12 too
        ("6.1", "520.61.05", False),
    ],
)
def test_cu126_selected_from_cu130(tmp_path, capability, driver, selected):
    default, other = two_environments(tmp_path)
    (entry,) = environments_file(default, [default, other])["environments"]
    assert entry["python"] == str(tmp_path / ".venv-cu126" / "bin" / "python")
    assert run_test(entry["when"], tmp_path, capability, driver) == selected


@pytest.mark.parametrize(
    "capability,driver,selected",
    [
        ("12.0", RECENT, True),
        ("12.0", OLD, False),
        ("8.6", RECENT, False),
        ("8.6", OLD, False),
        ("6.1", RECENT, False),
    ],
)
def test_cu130_selected_from_cu126(tmp_path, capability, driver, selected):
    default, other = two_environments(tmp_path)
    (entry,) = environments_file(other, [default, other])["environments"]
    assert run_test(entry["when"], tmp_path, capability, driver) == selected


def test_unknown_cuda_version(tmp_path):
    """No driver test for an unknown CUDA version"""
    default, other = two_environments(tmp_path)
    other.cuda = None
    (entry,) = environments_file(default, [default, other])["environments"]
    assert run_test(entry["when"], tmp_path, "8.0", OLD)


def test_with_experimaestro(tmp_path):
    """The file and its tests, as used in experimaestro job scripts"""
    environments = pytest.importorskip("experimaestro.launchers.environments")
    default, other = two_environments(tmp_path)
    default.prefix.mkdir()
    (default.prefix / ENVIRONMENTS_FILE).write_text(
        json.dumps(environments_file(default, [default, other]))
    )
    code = environments.shell_selection(
        str(default.python), environments.python_environments(default.prefix)
    )
    assert run_test(code + f'[ "$XPM_PYTHON" = "{other.python}" ]', tmp_path, "6.1")
    assert run_test(code + f'[ "$XPM_PYTHON" = "{default.python}" ]', tmp_path, "9.0")
    assert run_test(
        code + f'[ "$XPM_PYTHON" = "{other.python}" ]', tmp_path, "9.0", OLD
    )


def test_sync(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    archs = {".venv": CU130, ".venv-cu126": CU126}
    cuda = {".venv": "13.0", ".venv-cu126": "12.6"}
    torch = {".venv": "2.14.1+cu130", ".venv-cu126": "2.14.1+cu126"}
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs.get("env", {}).get("UV_PROJECT_ENVIRONMENT")))
        if command[1] == "sync":
            Path(kwargs["env"]["UV_PROJECT_ENVIRONMENT"]).mkdir(exist_ok=True)
            return SimpleNamespace(stdout="")
        env = Path(command[0]).parents[1].name
        if "importlib.metadata" in command[2]:
            # Missing files in the CUDA 12 environment, the first time
            broken = env == ".venv-cu126" and not any(
                "--reinstall-package" in c for c, _ in calls
            )
            state = {"broken": ["nvidia-cudnn-cu12"] if broken else []}
            return SimpleNamespace(stdout=json.dumps({**state, "torch": torch[env]}))
        assert "import json, torch" in command[2]
        return SimpleNamespace(
            stdout=json.dumps({"cuda": cuda[env], "archs": archs[env]})
        )

    def torch_imports():
        return [env for c, env in calls if c[1] == "-c" and "torch;" in c[2]]

    sync(tmp_path, ["--frozen"], uv="uv", runner=runner)

    syncs = [(c, env) for c, env in calls if c[1] == "sync"]
    assert syncs == [
        (
            ["uv", "sync", "--project", str(tmp_path), "--no-group", "cu126"]
            + ["--group", "cu130", "--frozen"],
            str(tmp_path / ".venv"),
        ),
        (
            ["uv", "sync", "--project", str(tmp_path), "--no-group", "cu130"]
            + ["--group", "cu126", "--frozen"],
            str(tmp_path / ".venv-cu126"),
        ),
        (
            ["uv", "sync", "--project", str(tmp_path), "--no-group", "cu130"]
            + ["--group", "cu126", "--reinstall-package", "nvidia-cudnn-cu12"]
            + ["--frozen"],
            str(tmp_path / ".venv-cu126"),
        ),
    ]
    assert len(torch_imports()) == 2

    def check():
        for name, other in ((".venv", ".venv-cu126"), (".venv-cu126", ".venv")):
            content = json.loads((tmp_path / name / ENVIRONMENTS_FILE).read_text())
            (entry,) = content["environments"]
            assert entry["python"] == str(tmp_path / other / "bin" / "python")
            assert entry["archs"] == archs[other]
            assert entry["cuda"] == cuda[other]
            assert content["build"] == {
                "torch": torch[name],
                "cuda": cuda[name],
                "archs": archs[name],
            }

    check()

    # Same torch versions: torch is not imported again
    calls.clear()
    sync(tmp_path, ["--frozen"], uv="uv", runner=runner)
    assert torch_imports() == []
    check()

    # A new torch version in one environment
    calls.clear()
    torch[".venv"] = "2.15.0+cu130"
    sync(tmp_path, ["--frozen"], uv="uv", runner=runner)
    assert len(torch_imports()) == 1
    check()


def test_cli(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from xpm_torch import cuda_sync
    from xpm_torch.cli import main

    calls = []
    monkeypatch.setattr(
        cuda_sync, "sync", lambda project, args, uv: calls.append((project, args))
    )
    result = CliRunner().invoke(
        main, ["uv-cuda-sync", "--project", str(tmp_path), "--frozen"]
    )
    assert result.exit_code == 0, result.output
    assert calls == [(tmp_path.absolute(), ("--frozen",))]
