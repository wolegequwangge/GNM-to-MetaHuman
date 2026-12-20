# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""UE 5.9 closest-point maps for lower LODs and secondary face meshes."""

import struct
import numpy as np
from epic_dna import Binary, positions, ROOT


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)


def wrap(src, driver):
    # 5.9 WrapDeformer::FromBinaryFile, both embedded mesh pointers null.
    if src.unpack("IH") != (2, 0):
        raise ValueError("Unknown wrap version")
    n = src.unpack("Q")
    rows = src.arr("i4", n * 20).reshape(n, 20)
    if not np.all(rows[:, :6] == [1, 0, 1, 1, 3, 1]):
        raise ValueError("Unexpected closest point header")
    ids = rows[:, 6:9]
    w = rows[:, 11:14].view("<f4")
    d = rows[:, 17:20].view("<f4").copy()
    if src.unpack("I") != 2:
        raise ValueError("Unknown wrap parameters")
    src.i += 14
    d[:, 2] += src.unpack("f")
    if src.matrix("i4").size:
        raise ValueError("Unexpected mapping override")
    a, b, c = driver[ids.T]
    tangent = unit(b - a)
    normal = unit(np.cross(b - a, c - a))
    bitangent = np.cross(normal, tangent)
    return (
        (w[:, :, None] * driver[ids]).sum(1)
        + d[:, 0:1] * tangent
        + d[:, 1:2] * bitangent
        + d[:, 2:] * normal
    )


def lashes(src, base, change):
    if src.unpack("IH") != (1, 0):
        raise ValueError("Unknown eyelash version")
    out = base.copy()
    covered = np.zeros(len(base), bool)
    for _ in range(src.unpack("Q")):
        if src.unpack("IB") != (1, 1):
            raise ValueError("Invalid eyelash group")
        ids = src.arr("i4", src.unpack("Q"))
        src.matrix()
        src.matrix()
        roots = src.arr("i4", src.unpack("Q"))
        out[ids] += change[roots].mean(0)
        covered[ids] = True
    if not covered.all():
        raise ValueError("Incomplete eyelash mapping")
    return out


def all_meshes(reader, vertices, root=ROOT):
    names = [reader.getMeshName(i) for i in range(reader.getMeshCount())]
    meshes = dict(
        zip([names[i] for i in (0, 1, 3, 4)], np.split(vertices.astype(float), [24049, 28295, 29065]))
    )
    data = (root / "asset_generation.binary").read_bytes()
    src = Binary(data)
    # The exact asset file is pinned in setup_epic. Each wrap block has a unique
    # version + mesh pointers + output count signature in this release.
    for i, driver in [(2, 1), (5, 0), (7, 0), (8, 0)]:
        sig = struct.pack("<IHQ", 2, 0, reader.getVertexPositionCount(i))
        if data.count(sig) != 1:
            raise ValueError(names[i])
        src.i = data.index(sig)
        meshes[names[i]] = wrap(src, meshes[names[driver]])
    meshes[names[6]] = lashes(
        src, positions(reader, 6).astype(float), meshes[names[0]] - positions(reader, 0)
    )
    src = Binary((root / "face_lod_generation.binary").read_bytes())
    if src.unpack("I") != 2:
        raise ValueError("Unknown LOD version")
    if set(src.text() for _ in range(src.unpack("Q"))) != set(meshes):
        raise ValueError("LOD0 names")
    drivers = {src.text(): src.text() for _ in range(src.unpack("I"))}
    for _ in range(src.unpack("I")):
        name = src.text()
        meshes[name] = wrap(src, meshes[drivers[name]])
    for _ in range(src.unpack("I")):
        name = src.text()
        if src.unpack("I") != 1:
            raise ValueError("Unknown snap version")
        source = src.text()
        a, b = [src.arr("i4", src.unpack("Q")) for _ in range(2)]
        meshes[name][b] = meshes[source][a]
    lods = {src.text(): src.unpack("I") for _ in range(src.unpack("I"))}
    # The last table is a redundant copy of the archetype meshes.
    if set(lods) != set(names) or set(meshes) != set(names) or src.unpack("I") != len(names):
        raise ValueError("Invalid LOD data")
    return [meshes[k].astype("f4") for k in names]
