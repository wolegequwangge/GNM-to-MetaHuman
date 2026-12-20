# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Build the single Blender extension from the checked-in source allowlist."""

from pathlib import Path
import hashlib
import zipfile
import tomllib

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "face_motion"
RELEASE = tomllib.loads((SRC / "blender_manifest.toml").read_text())["version"]


def build():
    target = ROOT / "dist" / f"face_motion-{RELEASE}.zip"
    target.parent.mkdir(exist_ok=True)
    files = {p.name: p for p in SRC.glob("*.py")}
    files["blender_manifest.toml"] = SRC / "blender_manifest.toml"
    files["LICENSE"] = SRC / "LICENSE"
    files["backend/LICENSE"] = ROOT / "LICENSE"
    files["LICENSING.md"] = ROOT / "LICENSING.md"
    for pattern in ("*.py", "requirements-*.txt"):
        for p in (ROOT / "backend").glob(pattern):
            files["backend/" + p.name] = p
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, src in sorted(files.items()):
            if src.is_symlink():
                raise ValueError(src)
            data = src.read_bytes()
            if name.endswith(".py"):
                compile(data, name, "exec")
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    (target.parent / "SHA256SUMS").write_text(f"{digest}  {target.name}\n")
    print(target, digest)


if __name__ == "__main__":
    build()
