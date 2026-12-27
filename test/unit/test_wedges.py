#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for wedge connectivity and orientation."""

import drjit as dr
import mitsuba as mi
import numpy as np

from sionna.rt import load_scene
from sionna.rt.utils.wedges import wedge_geometry, wedge_other_face


def test_wedge_after_merging_shapes(tmp_path):
    """A wall and roof can share an edge after vertex deduplication."""
    # Local edge 0 has the same endpoints in opposite order.
    (tmp_path / "wall.obj").write_text(
        "v 0 0 1\nv 1 0 1\nv 0 0 0\nf 1 2 3\n", encoding="ascii"
    )
    (tmp_path / "roof.obj").write_text(
        "v 1 0 1\nv 0 0 1\nv 0 1 1\nf 1 2 3\n", encoding="ascii"
    )
    scene_file = tmp_path / "scene.xml"
    scene_file.write_text("""
        <scene version="2.1.0">
            <bsdf type="diffuse" id="itu_concrete"/>
            <shape type="obj" id="wall">
                <string name="filename" value="wall.obj"/>
                <ref name="bsdf" id="itu_concrete"/>
            </shape>
            <shape type="obj" id="roof">
                <string name="filename" value="roof.obj"/>
                <ref name="bsdf" id="itu_concrete"/>
            </shape>
        </scene>
    """, encoding="ascii")

    scene = load_scene(str(scene_file), merge_shapes=True,
                       remove_duplicate_vertices=True)
    mesh, = scene.mi_scene.shapes()
    assert mesh.vertex_count() == 4
    other = wedge_other_face(mesh, mi.UInt([0, 1]), mi.UInt(0))
    assert dr.all(other == mi.UInt([1, 0]))


def test_swap_faces():
    """Swapping faces updates all face-dependent wedge data."""
    mesh = mi.Mesh("two-triangles", 4, 2)
    params = mi.traverse(mesh)
    params["vertex_positions"] = np.array(
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.]],
        dtype=np.float32,
    ).ravel()
    # The shared edge is local edge 0 of the first face and local edge 1
    # of the second face.
    params["faces"] = [0, 1, 2, 3, 1, 0]
    params.update()
    mesh.build_directed_edges()

    wedge = wedge_geometry(mi.MeshPtr(mesh), mi.UInt(0), mi.UInt(0))
    old_o = mi.Point3f(wedge.o)
    old_e_hat = mi.Vector3f(wedge.e_hat)
    old_n0 = mi.Normal3f(wedge.n0)
    old_nn = mi.Normal3f(wedge.nn)
    old_local_edge = mi.UInt(wedge.local_edge)
    old_endpoint = old_o + wedge.length * old_e_hat

    wedge.swap_faces(mi.Bool(True))

    assert dr.all(wedge.prim0 == 1)
    assert dr.all(wedge.primn == 0)
    # `swap_faces` does not update `local_edge`.
    assert dr.all(wedge.local_edge == old_local_edge)
    assert dr.allclose(wedge.n0, old_nn)
    assert dr.allclose(wedge.nn, old_n0)
    assert dr.allclose(wedge.o, old_endpoint)
    assert dr.allclose(wedge.e_hat, -old_e_hat)

    # Swapping a second time must restore the original representation.
    wedge.swap_faces(mi.Bool(True))
    assert dr.all(wedge.prim0 == 0)
    assert dr.all(wedge.primn == 1)
    assert dr.all(wedge.local_edge == old_local_edge)
    assert dr.allclose(wedge.n0, old_n0)
    assert dr.allclose(wedge.nn, old_nn)
    assert dr.allclose(wedge.o, old_o)
    assert dr.allclose(wedge.e_hat, old_e_hat)
