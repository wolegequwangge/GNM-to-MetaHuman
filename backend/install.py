# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Prepare a user-owned runtime. No changes to Blender Python or to system packages."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import setup_epic
import weights

CODE = Path(__file__).resolve().parent
UE = "6f69c116a96f7664f770d8b5cb6e05ca9cc33a09"
ORL = "d3d329bbd6992ac38adc1c1b24203ceb998f75c0"
GNM = "7f9126625a6d22b625c8645f2a6a956ede1d5006"
ROOT = Path.cwd()
JAX = ROOT / ".genv/bin/python"
RIG = ROOT / ".solver/bin/python"


def run(*args, cwd=ROOT):
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def read(*args):
    return subprocess.check_output(list(map(str, args)), text=True).strip()


def checkout(name, repository, commit, offline=False):
    path = ROOT / name
    git = ["git", "-C", path]
    if not (path / ".git").is_dir():
        if offline:
            raise RuntimeError(f"Expected a local checkout at {path}")
        if path.exists() and any(path.iterdir()):
            raise RuntimeError(f"Refusing to replace {path}")
        run("git", "init", "-q", path)
    current = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    if current.returncode:
        if offline:
            raise RuntimeError(f"Incomplete checkout at {path}")
        url = f"https://github.com/{repository}.git"
        cmd = [*git, "fetch", "--depth=1", "--no-tags"]
        if name == ".ue59":
            run(*git, "config", "remote.origin.url", url)
            run(*git, "config", "remote.origin.promisor", "true")
            run(*git, "config", "remote.origin.partialclonefilter", "blob:none")
            run(*git, "sparse-checkout", "set", "--no-cone", "/Engine/Build/Commit.gitdeps.xml")
            cmd += ["--filter=blob:none", "origin"]
        else:
            cmd += [url]
        try:
            run(*cmd, commit)
        except subprocess.CalledProcessError as exc:
            if name == ".ue59":
                raise RuntimeError(
                    "Unreal Engine repository unavailable. Check Epic GitHub access and Git sign-in, then retry."
                ) from exc
            raise
        run(*git, "checkout", "--detach", commit)
    if read(*git, "rev-parse", "HEAD") != commit:
        raise RuntimeError(f"Unexpected {name} revision. Expected {commit}")
    run(
        *git,
        "diff",
        "--quiet",
        "HEAD",
        "--",
        "Engine/Build/Commit.gitdeps.xml" if name == ".ue59" else ".",
    )
    print("Verified source", repository, commit[:12], flush=True)


def uv_command():
    executable = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    if not Path(executable).is_file():
        executable = ROOT / ".bootstrap/bin/uv"
        if not executable.is_file():
            run(sys.executable, "-m", "venv", ".bootstrap")
            run(".bootstrap/bin/python", "-m", "pip", "install", "--only-binary=:all:", "uv==0.11.14")
    return str(executable)


def install_python():
    uv = uv_command()
    for python in (JAX, RIG):
        if not python.exists():
            run(uv, "venv", "--python", "3.12", python.parent.parent)
        if read(python, "-c", "import sys;print(sys.version_info[:2])") != "(3, 12)":
            raise RuntimeError("Expected CPython 3.12 in " + str(python))
    run(
        uv,
        "pip",
        "install",
        "--python",
        JAX,
        "-r",
        CODE / "requirements-gnm.txt",
        "-e",
        ".gnm[predict,jax]",
    )
    run(
        uv,
        "pip",
        "install",
        "--python",
        RIG,
        "torch==2.7.0+cu128",
        "-r",
        CODE / "requirements-rig.txt",
        "--index",
        "https://download.pytorch.org/whl/cu128",
    )
    if not shutil.which("swig") or not shutil.which("cmake"):
        run(uv, "pip", "install", "--python", RIG, "swig>=4.2,<5", "cmake>=3.24,<4")
    os.environ["PATH"] = str(RIG.parent) + os.pathsep + os.environ["PATH"]


def build_bindings():
    base = read(RIG, "-c", "import sys; print(sys.base_prefix)")
    run(
        "cmake",
        "-S",
        ".orl",
        "-B",
        ".orl-build",
        "-DRL_BUILD_TESTS=OFF",
        "-DRL_BUILD_BENCHMARKS=OFF",
        "-DRL_BUILD_EXAMPLES=OFF",
        "-DRL_BUILD_PYTHON_WRAPPER=3.12",
        "-DPython3_EXECUTABLE=" + str(RIG),
        "-DPython3_ROOT_DIR=" + base,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG",
    )
    run("cmake", "--build", ".orl-build", "-j", "1")


def check():
    run(
        JAX,
        "-c",
        """import cv2, jax, numpy, gnm, optax, ai_edge_litert
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.predictors import landmarks,gmr
if jax.default_backend()!='gpu':raise SystemExit("JAX cannot use CUDA")
print("JAX",jax.__version__,jax.devices()[0].device_kind)""",
    )
    run(
        RIG,
        "-c",
        """import sys
sys.path.insert(0,sys.argv[1])
import torch, retarget
if not torch.cuda.is_available():raise SystemExit("PyTorch cannot use CUDA")
print("Torch",torch.__version__,torch.cuda.get_device_name())
# The SWIG wrapper owns the reader. Keep it alive across delegated calls.
reader=retarget.ep.read(retarget.ep.ROOT/"SKM_Face.dna")
joints=reader.getJointCount()
del reader
if joints!=870:raise SystemExit("Unexpected DNA joint count")
print("DNA joints",joints)""",
        CODE,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify", action="store_true", help="Verify installed resources without fetching"
    )
    args = parser.parse_args()
    # Never modify an existing linked runtime or its user-managed environments.
    if any(
        (ROOT / name).is_symlink()
        for name in (".solver", ".genv", ".orl-build", ".epic", ".weights", ".gnm", ".orl", ".ue59")
    ):
        args.verify = True
    os.environ.update(
        GIT_TERMINAL_PROMPT="0",
        UV_CONCURRENT_BUILDS="1",
        UV_CONCURRENT_DOWNLOADS="2",
        UV_CONCURRENT_INSTALLS="1",
        CMAKE_BUILD_PARALLEL_LEVEL="1",
    )
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("This preview supports Linux x86-64.")
    if sys.version_info < (3, 11):
        raise SystemExit("System Python 3.11+ required")
    for tool in ["git", "curl", "nvidia-smi", "uclampset"] + ([] if args.verify else ["c++", "make"]):
        if not shutil.which(tool):
            raise SystemExit(f"Missing system tool: {tool}")
    print("1/5  Checking Epic access", flush=True)
    checkout(".ue59", "UnrealEngine/UnrealEngine", UE, args.verify)
    if args.verify and any(not (ROOT / ".epic" / key).is_file() for key in setup_epic.REQUIRED):
        raise RuntimeError("Missing Epic asset")
    setup_epic.stage(ROOT / ".epic", offline=args.verify)
    print("2/5  Checking GNM and OpenRigLogic", flush=True)
    checkout(".gnm", "google/GNM", GNM, args.verify)
    checkout(".orl", "EpicGames/OpenRigLogic", ORL, args.verify)
    print("3/5  Python environments and RigLogic", flush=True)
    if not args.verify:
        install_python()
        build_bindings()
    print("4/5  Google model weights", flush=True)
    weights.install(args.verify)
    print("5/5  Testing CUDA, GNM and DNA", flush=True)
    check()
    ready = ROOT / "ready.tmp"
    ready.write_text(json.dumps(dict(gnm=GNM, ue=UE, orl=ORL, verified=time.time())))
    ready.replace(ROOT / "ready.json")
    print("Ready", flush=True)


if __name__ == "__main__":
    main()
