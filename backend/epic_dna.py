# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Thin interface to Epic OpenRigLogic 5.9, including the official DNA reader and writer."""

import os, sys
from pathlib import Path
import numpy as np

DIR = Path.cwd()
ROOT = DIR / ".epic"
for module in ["riglogic", "dna"]:
    sys.path.insert(0, str(DIR / ".orl-build/python" / module))
import dna
import riglogic


def status():
    if not dna.Status.isOk():
        raise RuntimeError(dna.Status.get().message)


def read(path):
    stream = dna.FileStream(str(path), dna.AccessMode_Read, dna.OpenMode_Binary)
    reader = dna.BinaryStreamReader(stream, dna.DataLayer_All)
    reader.read()
    status()
    return reader


def xyz(r, field, *args):
    return np.column_stack([getattr(r, "get" + field + ax + "s")(*args) for ax in "XYZ"]).astype(
        np.float32
    )


def positions(r, i):
    return xyz(r, "VertexPosition", i)


import json
import struct
from scipy import sparse
from scipy.spatial.transform import Rotation


class Binary:
    """Little-endian nls::io scalars, columns and strings."""

    def __init__(self, data):
        self.data = data
        self.i = 0

    def unpack(self, fmt):
        size = struct.calcsize("<" + fmt)
        vals = struct.unpack_from("<" + fmt, self.data, self.i)
        self.i += size
        return vals[0] if len(vals) == 1 else vals

    def text(self):
        n = self.unpack("I")
        if self.i + n > len(self.data):
            raise ValueError("Invalid string size")
        start = self.i
        self.i += n
        return self.data[start : self.i].decode()

    def arr(self, fmt, n):
        x = np.frombuffer(self.data, "<" + fmt, count=n, offset=self.i)
        self.i += x.nbytes
        return x

    def matrix(self, fmt="f4"):
        rows, cols = self.unpack("II")
        return self.arr(fmt, rows * cols).reshape(cols, rows)


def regional_pca(root=ROOT):
    # UE 5.9 IdentityBlendModel::LoadModelBinary. Each column is one mode.
    src = Binary((root / "geo_and_bindpose.pca").read_bytes())
    if src.unpack("II") != (0x88770001, 1):
        raise ValueError("Unsupported PCA header")
    count = src.unpack("I")
    mean = src.matrix()
    regions = {}
    for _ in range(count):
        name = src.text()
        modes = src.matrix()
        ids = src.matrix("u4").ravel().astype(np.int64)
        weights = src.matrix().ravel()
        for _ in range(src.unpack("Q")):
            src.text()
        if len(ids) != len(weights) or max(ids) >= len(mean):
            raise ValueError(name)
        regions[name] = (ids, weights.copy(), modes.reshape(len(modes), len(ids), 3).copy())
    if src.i != len(src.data) or len(regions) != 22 or mean.shape != (30705, 3):
        raise ValueError("Wrong identity data version")
    return mean.copy(), regions


def topology(reader, i, triangulate=True):
    layout = np.asarray(reader.getVertexLayoutPositionIndices(i))
    faces = [reader.getFaceVertexLayoutIndices(i, j) for j in range(reader.getFaceCount(i))]
    if not triangulate:
        return layout[np.asarray(faces)]
    return layout[np.asarray([(f[0], f[k - 1], f[k]) for f in faces for k in range(2, len(f))])]


def skin(reader, meshes):
    counts = []
    bones = []
    weights = []
    for i in meshes:
        for j in range(reader.getSkinWeightsCount(i)):
            ids = reader.getSkinWeightsJointIndices(i, j)
            bones.extend(ids)
            weights.extend(reader.getSkinWeightsValues(i, j))
            counts.append(len(ids))
    return (
        np.cumsum([0] + counts),
        np.asarray(bones, dtype=np.int64),
        np.asarray(weights, dtype=np.float32),
    )


def skeleton(r):
    parents = np.array([r.getJointParentIndex(i) for i in range(r.getJointCount())])
    t = xyz(r, "NeutralJointTranslation")
    angles = xyz(r, "NeutralJointRotation")
    rotations = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    origins = t.astype(float)
    for i, p in enumerate(parents[1:], 1):
        if not 0 <= p < i:
            raise ValueError("Expected parent before child")
        origins[i] = origins[p] + rotations[p] @ t[i]
        rotations[i] = rotations[p] @ rotations[i]
    return parents, t, angles, rotations, origins


def joint_matrix(r, lod=0):
    width = r.getRawControlCount() + r.getPSDCount()
    groups = []
    for i in range(r.getJointGroupCount()):
        cols = r.getJointGroupInputIndices(i)
        if cols:
            width = max(width, 1 + max(cols))
        n = r.getJointGroupLODs(i)[lod]
        if n and cols:
            rows = r.getJointGroupOutputIndices(i)[:n]
            vals = np.asarray(r.getJointGroupValues(i), dtype=np.float32).reshape(-1, len(cols))
            groups.append((rows, cols, vals[:n]))
    mat = np.zeros((r.getJointCount() * 9, width), np.float32)
    for rows, cols, block in groups:
        mat[np.ix_(rows, cols)] += block
    return mat


def quad_split(base, q):
    # Prefer a consistent winding, then smaller circumradius / shortest edge.
    def quality(a, b, c):
        u, v = b - a, c - b
        n = np.cross(u, v)
        lengths = np.stack([np.linalg.norm(x, axis=1) for x in (u, v, c - a)])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = lengths.prod(0) / np.linalg.norm(n, axis=1) / lengths.min(0)
        return n, np.nan_to_num(ratio, nan=np.inf)

    def score(a, b, c, d):
        u, s = quality(a, b, c)
        v, t = quality(a, c, d)
        return (u * v).sum(1) < 0, np.maximum(s, t)

    a, b, c, d = base[q.T]
    rev1, cost1 = score(a, b, c, d)
    rev2, cost2 = score(b, c, d, a)
    return np.where(rev1 != rev2, rev1, cost1 > cost2)


def body_data(root=ROOT):
    r = read(root / "body_model.dna")
    v = positions(r, 0)
    quads = topology(r, 0, False)
    names = [r.getRawControlName(i) for i in range(r.getRawControlCount())]
    n = len(names)
    G = np.zeros((n, r.getGUIControlCount() - n), np.float32)
    for i, j, slope in zip(
        r.getGUIToRawInputIndices(), r.getGUIToRawOutputIndices(), r.getGUIToRawSlopeValues()
    ):
        if i >= n:
            G[j, i - n] += slope
    channels = dict(zip(r.getBlendShapeChannelOutputIndices(), r.getBlendShapeChannelInputIndices()))
    count = r.getBlendShapeTargetCount(0)
    rows = []
    cols = []
    values = []
    for k in range(count):
        ids = r.getBlendShapeTargetVertexIndices(0, k)
        rows.append(np.asarray(ids))
        cols.append(np.full(len(ids), channels[r.getBlendShapeChannelIndex(0, k)]))
        values.append(xyz(r, "BlendShapeTargetDelta", 0, k))
    parents, _, _, rot, joints = skeleton(r)
    J = joint_matrix(r).reshape(len(joints), 9, n)[:, :3, count:].astype(float)
    for i, p in enumerate(parents[1:], 1):
        J[i] = J[p] + rot[p] @ J[i]
    offsets, bones, weights = skin(r, [0])
    skin_mat = sparse.csr_matrix((weights, bones, offsets), shape=(len(v), len(joints)))
    change = (skin_mat @ J.reshape(len(joints), -1)).reshape(len(v), 3, n - count)
    rr, cc = np.nonzero((change != 0).any(1))
    rows.append(rr)
    cols.append(cc + count)
    values.append(change[rr, :, cc].astype(np.float32))
    estimator = json.loads(r.getMetaDataValue("pca_model"))["joint_estimator"]
    dep = sorted({j for i, j in zip(estimator["jjR"], estimator["jjC"]) if i != j})
    jj = sparse.csr_matrix(
        (estimator["jjV"], (estimator["jjC"], estimator["jjR"])), shape=(len(joints), len(joints))
    )
    surface = {j: i for i, j, w in zip(estimator["jvR"], estimator["jvC"], estimator["jvV"]) if w == 1}
    return dict(
        dependent=np.asarray(dep),
        coupling=jj[dep].toarray().astype("f4"),
        surface=np.asarray(list(surface)),
        surface_vids=np.asarray(list(surface.values())),
        joint_names=[r.getJointName(i) for i in range(len(joints))],
        names=names,
        base=v,
        quads=quads,
        diagonal=quad_split(v, quads),
        global_map=G,
        rows=np.concatenate(rows),
        cols=np.concatenate(cols),
        values=np.concatenate(values),
        joint_base=joints.astype(np.float32),
        joint_basis=J.astype(np.float32),
    )


def metadata(root=ROOT):
    points = json.loads((root / "face_landmarks.json").read_text())
    marks = json.loads((root / "landmarks_config.json").read_text())
    return dict(
        markers={k: a["vID"] for k, a in marks.items()},
        points={
            k: a["vID"]
            for k, a in points.items()
            if "vID" in a
            and a.get("mesh", "head_lod0_mesh") == "head_lod0_mesh"
            and not k.startswith("pt_tooth")
        },
    )


def registration(head, body, root=ROOT):
    # Keep the original A solver's head/body frame and seam mask for old identity coefficients.
    x = np.c_[head.astype(float), np.ones(len(head))]
    sel = head[:, 1] > 138
    for _ in range(3):
        fit = np.linalg.lstsq(x[sel], body[: len(head)][sel], rcond=None)[0]
        sel &= np.linalg.norm(x @ fit - body[: len(head)], axis=1) < 0.03
    masks = json.loads((root / "masks_face.json").read_text())
    weight = np.ones(len(head))
    for i, f in masks["body_blend2"]:
        weight[i] = 1 - 0.62 * f
    for i, _ in masks["neck_seam"]:
        weight[i] = 0
    height = np.clip((head[:, 1].astype(float) - 131.7) / 6.3, 0, 1)
    return fit.T.astype(np.float32), (weight * height**2 * (3 - 2 * height)).astype(np.float32)
