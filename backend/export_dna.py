# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Export A's neutral identity, with original RigLogic, bind and LOD data."""

from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import epic_dna as ep
from epic_lod import all_meshes
from model import Identity

OUT = ep.DIR / "dna_out"


def bind_pose(m, template, world, native):
    # StateToDna and CopyBodyJointsToFace(..., bUpdateDescendentJoints=false).
    p, _, angles, R, _ = ep.skeleton(template)
    if not native:
        shared = m.shared_face.cpu().numpy()
        body = ep.read(m.root / "body_model.dna")
        R[shared] = ep.skeleton(body)[3][m.shared_body.cpu().numpy()]
        local = R.copy()
        local[1:] = R[p[1:]].transpose(0, 2, 1) @ R[1:]
        changed = np.union1d(shared, np.flatnonzero(np.isin(p, shared)))
        angles[changed] = Rotation.from_matrix(local[changed]).as_euler("xyz", degrees=True)
    t = world.astype(float)
    t[1:] = np.einsum("nji,nj->ni", R[p[1:]], t[1:] - t[p[1:]])
    return t.astype("f4"), angles, R


def vertex_normals(r, i, v):
    # The pinned DNA has a unique normal per position (UV layout seams allowed).
    if r.getVertexLayoutPositionIndices(i) != r.getVertexLayoutNormalIndices(i):
        raise ValueError("Split normals require a new normal layout")
    faces = ep.topology(r, i)
    a, b, c = v.astype(float)[faces.T]
    n = np.zeros(v.shape)
    cross = np.cross(b - a, c - a)
    for j in faces.T:
        np.add.at(n, j, cross)
    length = np.linalg.norm(n, axis=1)
    bad = length < 1e-12
    n[bad] = ep.xyz(r, "VertexNormal", i)[bad]
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype("f4")


def write(path, r, t, angles, meshes):
    dna = ep.dna
    stream = dna.FileStream(str(path), dna.AccessMode_Write, dna.OpenMode_Binary)
    w = dna.BinaryStreamWriter(stream)
    w.setFrom(r)
    w.setName(path.stem)
    w.setNeutralJointTranslations(t.tolist())
    w.setNeutralJointRotations(angles.tolist())
    for i, v in enumerate(meshes):
        if v.shape != (r.getVertexPositionCount(i), 3) or not np.isfinite(v).all():
            raise ValueError(r.getMeshName(i))
        w.setVertexPositions(i, v.tolist())
        w.setVertexNormals(i, vertex_normals(r, i, v).tolist())
    w.write()
    ep.status()


@torch.no_grad()
def export(m, face, native, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    r = ep.read(m.root / "SKM_Face.dna")
    joints, v = m.face_bind(face, native)
    t, angles, _ = bind_pose(m, r, joints.cpu().numpy(), native)
    meshes = all_meshes(r, v.cpu().numpy(), m.root)
    path = out / ("A_native.dna" if native else "A_face.dna")
    write(path, r, t, angles, meshes)
    print("Exported", path, path.stat().st_size, "bytes")
    return path
