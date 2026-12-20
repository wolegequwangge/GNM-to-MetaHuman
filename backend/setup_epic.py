# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Stage unmodified UE GitDependencies files, by name, outside the source tree."""

from pathlib import Path
import argparse, gzip, hashlib, json, xml.etree.ElementTree as ET
import urllib.request

HERE = Path.cwd()
MANIFEST = HERE / ".ue59/Engine/Build/Commit.gitdeps.xml"
REQUIRED = {
    "SKM_Face.dna",
    "body_model.dna",
    "skin_model.binary",
    "geo_and_bindpose.pca",
    "masks_face.json",
    "landmarks_config.json",
    "face_landmarks.json",
    "asset_generation.binary",
    "face_lod_generation.binary",
}


def check(b, sha):
    if hashlib.sha1(b).hexdigest() != sha:
        raise ValueError("GitDependencies hash mismatch: " + sha)


def stage(dest, cache=None, *, offline=False, required=REQUIRED, prefix="Engine/Plugins/MetaHuman/"):
    raw = MANIFEST.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "0f805bf7657f34d6b6ef2eb4c1b118b03413420ae754968ce562464944f9117e"
    ):
        raise ValueError("Use UE 5.9 commit 6f69c116a96f7664f770d8b5cb6e05ca9cc33a09")
    root = ET.fromstring(raw)
    files = {
        Path(t.attrib["Name"]).name: t.attrib
        for t in root.find("Files")
        if t.attrib["Name"].startswith(prefix) and Path(t.attrib["Name"]).name in required
    }
    blobs = {e.get("Hash"): e.attrib for e in root.find("Blobs")}
    packs = {e.get("Hash"): e.attrib for e in root.find("Packs")}
    dest.mkdir(exist_ok=True, parents=True)
    if set(files) != required:
        raise ValueError(required - files.keys())
    local = {}
    last = None
    if cache:
        for p in cache.iterdir():
            if p.is_file():
                with p.open("rb") as f:
                    local[hashlib.file_digest(f, "sha1").hexdigest()] = p
    for name, item in files.items():
        target = dest / name
        sha = item["Hash"]
        if target.exists():
            b = target.read_bytes()
        elif offline:
            raise FileNotFoundError(name)
        elif sha in local:
            b = local[sha].read_bytes()
        else:
            blob = blobs[sha]
            pack = packs[blob["PackHash"]]
            url = "/".join([root.get("BaseUrl"), pack["RemotePath"], pack["Hash"]])
            if url != last:
                with urllib.request.urlopen(url, timeout=120) as r:
                    compressed = r.read()
                if len(compressed) != int(pack["CompressedSize"]):
                    raise ValueError("Pack size mismatch")
                data = gzip.decompress(compressed)
                check(data, pack["Hash"])
                last = url
            a = int(blob["PackOffset"])
            b = data[a : a + int(blob["Size"])]
        check(b, sha)
        if not target.exists():
            tmp = target.with_name(target.name + ".part")
            tmp.write_bytes(b)
            tmp.replace(target)
        item["sha256"] = hashlib.sha256(b).hexdigest()
        print(name, len(b), sha)
    if not offline:
        (dest / "manifest.json").write_text(json.dumps(files, indent=2))
