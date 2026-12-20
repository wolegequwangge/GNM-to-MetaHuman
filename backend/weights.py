# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Pinned files from Google's public Hugging Face repositories."""

import hashlib
from pathlib import Path
import subprocess

GLR = "glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small/"
GMR = "gmr-v4/resolve/d035e2875e132e7b82924862c5e05974b041364c/v4_0/tflite/gmr_head/"
HEAD = "gnm-v4/resolve/e79c193317f634d9d608118cd15035fe7ed69a03/v4_0/"
FILES = {
    "glr_small/metadata.json": (
        GLR,
        74506,
        "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2",
    ),
    "glr_small/model.tflite": (
        GLR,
        33359088,
        "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174",
    ),
    "gmr/metadata.json": (
        GMR,
        1615,
        "2f5a27643cbf29a6d534668f2228aa8b86e2d701e61c9c78d19225025dad15e8",
    ),
    "gmr/model.tflite": (
        GMR,
        1872660656,
        "6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877",
    ),
    "v4_0/gnm_head.npz": (
        HEAD,
        53838789,
        "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44",
    ),
}


def valid(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha


def fetch(folder, key, offline=False):
    prefix, size, sha = FILES[key]
    target = folder / key
    if valid(target, size, sha):
        print("Verified cache", key, flush=True)
        return
    if offline:
        raise RuntimeError(f"Missing or changed model: {key}")
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_name(target.name + ".part")
    url = "https://huggingface.co/google/" + prefix + target.name
    cmd = [
        "curl",
        "-qfsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--max-redirs",
        "5",
        "--connect-timeout",
        "25",
        "--retry",
        "3",
        "--speed-limit",
        "1024",
        "--speed-time",
        "120",
        "--max-filesize",
        str(size),
    ]
    print("Downloading", key, size, "bytes", flush=True)
    if not valid(part, size, sha):
        resume = part.exists() and 0 < part.stat().st_size < size
        if resume:
            subprocess.run(cmd + ["-C", "-", "-o", str(part), url], check=False)
        if not valid(part, size, sha):
            subprocess.run(cmd + ["-o", str(part), url], check=True)
    if not valid(part, size, sha):
        raise RuntimeError(f"SHA-256 or length mismatch for {key}")
    part.replace(target)
    print("Verified download", key, flush=True)


def install(offline=False):
    for key in FILES:
        fetch(Path(".weights"), key, offline)
