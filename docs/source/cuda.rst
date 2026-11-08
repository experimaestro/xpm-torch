Several CUDA versions on a cluster
==================================

A torch build only has kernels for some GPU generations: e.g. the CUDA 12.6
builds (``cu126``) have none for Blackwell GPUs (``sm_120``), while the CUDA 13
ones (``cu130``) have none for Pascal or Volta GPUs (``sm_50`` to ``sm_70``,
e.g. Titan X/Xp/V or V100). On a cluster with both kinds of GPUs, a single
environment cannot run everywhere: with no kernel for the GPU, torch fails with
``no kernel image is available for execution on the device``. A torch build
also needs a driver recent enough for its CUDA version.

``xpm-torch uv-cuda-sync`` creates one uv environment per torch build, and experimaestro
then runs each SLURM job with the environment whose build has kernels for the
allocated GPU (see `Python environments chosen on the node
<https://experimaestro-python.readthedocs.io/en/latest/launchers/index.html#slurm-python-environments>`_
in the experimaestro documentation; this needs an experimaestro version with
this feature, after 2.10.0).

The project
-----------

Declare each torch build as a dependency group, the groups being in conflict, with
one of them in ``default-groups`` (used by ``uv sync`` and ``uv run``):

.. code-block:: toml

    [project]
    # torch can also come from other dependencies
    dependencies = ["torch>=2.11"]

    [dependency-groups]
    cu126 = ["torch==2.14.1"]
    cu130 = ["torch==2.14.1"]

    [tool.uv]
    default-groups = ["cu130"]
    conflicts = [[{ group = "cu126" }, { group = "cu130" }]]

    [tool.uv.sources]
    torch = [
      { index = "pytorch-cu126", group = "cu126", marker = "sys_platform == 'linux'" },
      { index = "pytorch-cu130", group = "cu130", marker = "sys_platform == 'linux'" },
    ]

    [[tool.uv.index]]
    name = "pytorch-cu126"
    url = "https://download.pytorch.org/whl/cu126"
    explicit = true

    [[tool.uv.index]]
    name = "pytorch-cu130"
    url = "https://download.pytorch.org/whl/cu130"
    explicit = true

Both builds come from the same lock file, so the environments have the same
packages. Groups (rather than extras) are not part of the published metadata of
the package. On other platforms (here macOS), torch comes from PyPI.

Synchronizing the environments
------------------------------

On a node with internet access (compute nodes often have none, e.g. the login
node):

.. code-block:: sh

    uv run xpm-torch uv-cuda-sync && uv run experimaestro run ...

``xpm-torch uv-cuda-sync`` (other arguments are given to ``uv sync``, e.g.
``--frozen``):

- synchronizes the default environment (``.venv``, or ``UV_PROJECT_ENVIRONMENT``)
  with the default group, and one environment ``.venv-<group>`` per other group
  (here ``.venv-cu126``);
- reinstalls the NVIDIA packages with missing files: when an environment changes
  of CUDA version, the old and new packages can share files (cuDNN, NCCL,
  cuSPARSELt, NVSHMEM), deleted when the old ones are uninstalled (torch then
  fails with ``ImportError: libcudnn.so.9``);
- reads the CUDA version and the GPU architectures of the torch build of each
  environment (importing torch only when its version changed since the last
  synchronization: they are recorded in ``experimaestro-envs.json``), and writes in each one the ``experimaestro-envs.json`` file,
  listing the other environments with a test on the GPU of the node. An
  environment is *usable* when its build has kernels for the GPU (a kernel for
  ``sm_XY`` runs on GPUs ``X.Y`` to ``X.9``) and the driver supports its CUDA
  version (CUDA 12: driver 525.60.13 or later, CUDA 13: 580.65.06 or later); an
  environment is chosen when it is usable and the current one is not. For
  example, on an A100 (``sm_80``) whose driver is too old for CUDA 13, jobs run
  with the cu126 environment.

Jobs without a GPU run with the environment of the experiment, and each job
reports the Python interpreter it uses in its standard error
(``experimaestro: Python interpreter ...``). To check the environment a job
would use on a node, e.g. in an interactive SLURM job:

.. code-block:: sh

    uv run experimaestro tools environments --check

Run ``xpm-torch uv-cuda-sync`` again after any change of the lock file, and not while jobs
are running (it replaces their packages).
