"""``xpm-torch uv-cuda-sync``: one uv environment per torch build (CUDA version)

A torch build only has kernels for some GPU generations (e.g. cu126: up to
``sm_90``; cu130: from ``sm_75``). The project declares each build as a
dependency group, the groups being in conflict, with one of them in
``default-groups`` (see the documentation). This command synchronizes the
default environment (``.venv``, or ``UV_PROJECT_ENVIRONMENT``) with the default
group, and one environment ``.venv-<group>`` per other group. It then writes in
each one the ``experimaestro-envs.json`` file listing the other environments,
with a test on the GPU and its driver: in SLURM jobs, experimaestro then runs the
task with an environment whose build has kernels for the GPU, and whose CUDA
version is supported by the driver.
"""

import json
import os
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import click

ENVIRONMENTS_FILE = "experimaestro-envs.json"
"""Read by experimaestro (``experimaestro.launchers.environments``)"""

BUILD = (
    "import json, torch; f = getattr(torch._C, '_cuda_getArchFlags', None); "
    "cuda = torch.version.cuda; "
    "print(json.dumps({'cuda': cuda, "
    "'archs': f().split() if f is not None and cuda else []}))"
)
"""Prints the CUDA version and the GPU architectures of the torch build (JSON):
imports torch, so only run when the torch version changed"""

MINIMUM_DRIVERS = {11: "450.80.02", 12: "525.60.13", 13: "580.65.06"}
"""Minimum Linux driver for each CUDA major version (CUDA minor version
compatibility, from the CUDA compatibility documentation)"""

STATE = (
    "import importlib.metadata as m, json\n"
    "broken, torch = [], None\n"
    "for d in m.distributions():\n"
    "    name = (d.metadata['Name'] or '').lower()\n"
    "    if name == 'torch':\n"
    "        torch = d.version\n"
    "    if name.startswith('nvidia-') and any(\n"
    "        not str(f).startswith('..') and not f.locate().exists()\n"
    "        for f in d.files or ()\n"
    "    ):\n"
    "        broken.append(name)\n"
    "print(json.dumps({'broken': broken, 'torch': torch}))\n"
)
"""Prints (JSON, without importing torch) the installed torch version, and the
NVIDIA packages with missing files: switching the CUDA version of an environment
can delete files shared by the old and new packages"""

GPU = (
    "gpu=$(nvidia-smi --query-gpu=compute_cap,driver_version --format=csv,noheader"
    " 2>/dev/null | head -n 1); cap=${gpu%%,*}; driver=${gpu##*, }"
)
"""Shell code setting ``cap`` (compute capability, e.g. 8.6) and ``driver``
(e.g. 580.65.06) for the first GPU (empty without GPU)"""

AT_LEAST = (
    'awk -v a="$driver" -v b={} \'BEGIN {{ n = split(a, x, "."); split(b, y, ".");'
    " for (i = 1; i <= 3; i++) {{ if (x[i] + 0 > y[i] + 0) exit 0;"
    " if (x[i] + 0 < y[i] + 0) exit 1 }} exit (n == 0) }}'"
)
"""Shell test: is the driver version at least the given one"""


@dataclass
class Environment:
    group: str
    prefix: Path
    archs: list[str] = field(default_factory=list)
    cuda: str | None = None
    """CUDA version of the torch build (e.g. 13.0)"""
    torch: str | None = None
    """Version of torch (e.g. 2.14.1+cu130)"""

    @property
    def python(self) -> Path:
        return self.prefix / "bin" / "python"


def parse_arch(arch: str) -> tuple[int, int] | None:
    """``sm_86`` -> (8, 6), ``sm_120`` -> (12, 0), ``sm_90a`` -> (9, 0)"""
    if not arch.startswith("sm_"):
        return None
    digits = "".join(c for c in arch[3:] if c.isdigit())
    if len(digits) < 2:
        return None
    return int(digits[:-1]), int(digits[-1])


def capability_pattern(archs: list[str]) -> str | None:
    """Extended regular expression matching the compute capabilities of the
    GPUs a build runs on: a kernel for ``sm_XY`` runs on ``X.Y`` to ``X.9``
    (None if the build has no CUDA kernel)"""
    minors: dict[int, int] = {}
    for arch in archs:
        if (parsed := parse_arch(arch)) is not None:
            major, minor = parsed
            minors[major] = min(minor, minors.get(major, 9))
    if not minors:
        return None
    parts = [f"{major}\\.[{minor}-9]" for major, minor in sorted(minors.items())]
    return f"^({'|'.join(parts)})$"


def minimum_driver(cuda: str | None) -> str | None:
    """Minimum driver for a CUDA version (None if unknown)"""
    if not cuda:
        return None
    return MINIMUM_DRIVERS.get(int(cuda.split(".")[0]))


def usable_test(env: Environment) -> str | None:
    """Shell test (after :data:`GPU`): the build has kernels for the GPU, and the
    driver supports its CUDA version (None: never usable)"""
    if (pattern := capability_pattern(env.archs)) is None:
        return None
    test = f"printf %s \"$cap\" | grep -Eq '{pattern}'"
    if (driver := minimum_driver(env.cuda)) is not None:
        test += " && " + AT_LEAST.format(driver)
    return test


def selection_test(env: Environment, current: Environment) -> str | None:
    """Shell test selecting ``env`` when it is usable on the node, but the current
    environment is not (None: never)"""
    if (usable := usable_test(env)) is None:
        return None
    test = f"{GPU}; {usable}"
    if (fallback := usable_test(current)) is not None:
        test += f" && ! {{ {fallback}; }}"
    return test


def environments_file(current: Environment, envs: list[Environment]) -> dict:
    """The content of ``experimaestro-envs.json`` for an environment"""
    entries = []
    for env in envs:
        if env is current or (test := selection_test(env, current)) is None:
            continue
        entries.append(
            {
                "python": str(env.python.absolute()),
                "when": test,
                "group": env.group,
                "cuda": env.cuda,
                "archs": env.archs,
            }
        )
    build = {"torch": current.torch, "cuda": current.cuda, "archs": current.archs}
    return {"environments": entries, "build": build}


def cached_build(env: Environment) -> dict | None:
    """The build recorded by a previous synchronization, if any"""
    try:
        return json.loads((env.prefix / ENVIRONMENTS_FILE).read_text())["build"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def torch_groups(pyproject: dict) -> tuple[str, list[str]]:
    """(default group, other groups) of the conflicting groups that include a
    default group"""
    uv = pyproject.get("tool", {}).get("uv", {})
    defaults = set(uv.get("default-groups", []))
    for conflict in uv.get("conflicts", []):
        groups = [item.get("group") for item in conflict]
        if None in groups:
            continue
        default = [g for g in groups if g in defaults]
        if len(default) == 1:
            return default[0], [g for g in groups if g != default[0]]
    raise click.ClickException(
        "No conflicting dependency groups with exactly one default group in"
        " [tool.uv] (conflicts and default-groups)"
    )


def environments(project: Path, pyproject: dict) -> list[Environment]:
    default, others = torch_groups(pyproject)
    prefix = os.environ.get("UV_PROJECT_ENVIRONMENT")
    main = Path(prefix) if prefix else project / ".venv"
    if not main.is_absolute():
        main = project / main
    return [Environment(default, main)] + [
        Environment(group, project / f".venv-{group}") for group in others
    ]


def uv_sync(uv, project, env, groups, args, reinstall=(), runner=subprocess.run):
    command = [uv, "sync", "--project", str(project)]
    for group in groups:
        if group != env.group:
            command += ["--no-group", group]
    command += ["--group", env.group]
    for name in reinstall:
        command += ["--reinstall-package", name]
    runner(
        [*command, *args],
        check=True,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(env.prefix)},
    )


def python_output(env: Environment, code: str, runner=subprocess.run) -> str:
    out = runner(
        [str(env.python), "-c", code], check=True, capture_output=True, text=True
    )
    return out.stdout


def sync(project: Path, args=(), uv="uv", runner=subprocess.run):
    """Synchronizes the environments and writes their ``experimaestro-envs.json``"""
    pyproject = tomllib.loads((project / "pyproject.toml").read_text())
    envs = environments(project, pyproject)
    groups = [env.group for env in envs]
    for env in envs:
        click.echo(f"uv-cuda-sync: {env.group} -> {env.prefix}")
        uv_sync(uv, project, env, groups, args, runner=runner)
        state = json.loads(python_output(env, STATE, runner))
        if broken := state["broken"]:
            click.echo(f"uv-cuda-sync: reinstalling {', '.join(broken)}")
            uv_sync(uv, project, env, groups, args, broken, runner)
        env.torch = state["torch"]
        cached = cached_build(env)
        if env.torch is None:
            build = {"cuda": None, "archs": []}
        elif cached is not None and cached.get("torch") == env.torch:
            build = cached  # torch did not change: no need to import it
        else:
            build = json.loads(python_output(env, BUILD, runner))
        env.cuda, env.archs = build["cuda"], build["archs"]
    for env in envs:
        content = environments_file(env, envs)
        (env.prefix / ENVIRONMENTS_FILE).write_text(json.dumps(content, indent=2))
    for env in envs:
        click.echo(
            f"{env.group}: torch {env.torch or '-'}, CUDA {env.cuda or '-'},"
            f" {' '.join(env.archs) or 'no CUDA kernel'}"
            f" (driver >= {minimum_driver(env.cuda) or '?'})"
        )
    return envs


@click.command("uv-cuda-sync", context_settings={"ignore_unknown_options": True})
@click.option(
    "--project",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("."),
    help="Project directory (with pyproject.toml)",
)
@click.argument("uv_args", nargs=-1, type=click.UNPROCESSED)
def uv_cuda_sync(project: Path, uv_args):
    """Synchronizes one uv environment per torch build (other arguments are
    given to uv sync, e.g. --frozen)"""
    sync(project.absolute(), uv_args, uv=os.environ.get("UV", "uv"))
