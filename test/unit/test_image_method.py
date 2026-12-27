#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import pytest

import mitsuba as mi
import numpy as np
import drjit as dr

import sionna.rt as rt
from sionna.rt import load_scene, InteractionType
from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
from sionna.rt.path_solvers.image_method import ImageMethod


############################################################
# Utilities
############################################################

def check_specular_path(source, target, int_types, vertices, normals, edge_vecs):
    r"""
    Check that all the specular reflection and refraction in a specular chain
    are correctly reflected/refracted.
    """

    depth = np.where(int_types == InteractionType.NONE)[0]
    depth = depth[0] if depth.size > 0 else int_types.shape[0]

    int_types = int_types[:depth]
    vertices = vertices[:depth]
    normals = normals[:depth]

    # [depth + 2, 3]
    source = np.expand_dims(source, axis=0)
    target = np.expand_dims(target, axis=0)
    vertices = np.concatenate([source, vertices, target], axis=0)
    # Direction of the rays
    # [depth + 1, 3]
    directions = vertices[1:] - vertices[:-1]
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)

    valid = True
    for d in range(depth):
        # Negative incoming ray direction
        in_dir = -directions[d]
        # Outgoing ray direction
        out_dir = directions[d+1]
        # Specular reflection
        if int_types[d] == InteractionType.SPECULAR:
            normal = normals[d]
            normal = normal*np.sign(np.dot(normal, in_dir))
            sum_in_out = in_dir + out_dir
            sum_in_out /= np.linalg.norm(sum_in_out, keepdims=True)
            cos_dis = 1. - np.dot(normal, sum_in_out)
            valid = np.isclose(cos_dis, 0., atol=1e-3)
        elif int_types[d] == InteractionType.REFRACTION:
            cos_dis = 1. - np.dot(-in_dir, out_dir)
            valid = np.isclose(cos_dis, 0., atol=1e-3)
        elif int_types[d] == InteractionType.DIFFRACTION:
            cos_in = np.dot(-in_dir, edge_vecs[d])
            cos_out = np.dot(out_dir, edge_vecs[d])
            valid = np.isclose(cos_in, cos_out, atol=1e-2)
        elif int_types[d] == InteractionType.DIFFUSE:
            valid = False # Should not happen
        if not valid:
            break

    return valid

def compute_face_normals(scene):

    def normal(p1, p2, p3):
        n = dr.cross(p2 - p1, p3 - p1).numpy()
        n /= np.linalg.norm(n)
        return n

    face_normals = {}
    for shape in scene.mi_scene.shapes():
        shape_ind = dr.reinterpret_array(mi.UInt, mi.ShapePtr(shape))[0]
        face_normals[shape_ind] = {}
        face_count = shape.face_count()
        for i in range(face_count):
            vis = shape.face_indices(i)
            vps = [shape.vertex_position(vi) for vi in vis]
            n = normal(*vps)
            face_normals[shape_ind][i] = n[:,0]

    return face_normals

def ray_trace(scene, sources, targets, num_samples, max_num_paths, max_depth,
              specular_reflection, diffuse_reflection, diffraction, refraction):

    cand_gen = SBCandidateGenerator()
    im = ImageMethod()

    paths = cand_gen(scene.mi_scene, sources, targets, num_samples,
                     max_num_paths, max_depth, los=False,
                     specular_reflection=specular_reflection,
                     diffuse_reflection=diffuse_reflection,
                     diffraction=diffraction, edge_diffraction=diffraction,
                     refraction=refraction, seed=42)
    paths.shrink()
    paths = im(scene.mi_scene, paths, diffraction, True, sources, targets)
    paths.discard_invalid()
    num_paths = paths.buffer_size

    # Interaction types
    int_types = paths.interaction_types.numpy()

    # Vertices
    vertices_x = paths.vertices_x.numpy()
    vertices_y = paths.vertices_y.numpy()
    vertices_z = paths.vertices_z.numpy()
    vertices = np.stack([vertices_x, vertices_y, vertices_z], axis=-1)

    # Paths sources and targets indices
    src_indices = paths.source_indices.numpy()
    tgt_indices = paths.target_indices.numpy()

    # Normals
    face_normals = compute_face_normals(scene)
    shapes_ind = paths.shapes.numpy()
    prims_ind = paths.primitives.numpy()
    normals = []
    edge_vecs = []
    for p in range(num_paths):
        normals.append([])
        edge_vecs.append([])
        for d in range(max_depth):
            si = shapes_ind[p][d]
            it = int_types[p][d]
            if it == InteractionType.NONE:
                n = np.array([0., 0., 0.])
                e = np.array([0., 0., 0.])
            elif it == InteractionType.DIFFRACTION:
                n = np.array([0., 0., 0.])
                wedge = paths.diffracting_wedges
                e = wedge.e_hat.numpy().T[p]
            else:
                e = np.array([0., 0., 0.])
                pi = prims_ind[p][d]
                n = face_normals[si][pi]
            normals[p].append(n)
            edge_vecs[p].append(e)
    normals = np.array(normals)
    edge_vecs = np.array(edge_vecs)

    sources = sources.numpy()
    sources = np.transpose(sources, [1, 0])
    targets = targets.numpy()
    targets = np.transpose(targets, [1, 0])

    sources = np.take(sources, src_indices, axis=0)
    targets = np.take(targets, tgt_indices, axis=0)

    return sources, targets, int_types, vertices, normals, edge_vecs

def ray_trace_box_scene(scattering_coefficient):

    scene = load_scene(rt.scene.box, merge_shapes=False)
    box = scene.get("box")

    box.radio_material = rt.ITURadioMaterial(
                            name="metal-mat",
                            itu_type="metal",
                            thickness=1.0,
                            scattering_coefficient=scattering_coefficient)

    # 2 sources
    sources = mi.Point3f([-3., -3],
                         [1., -1.],
                         [2.5, 2.5])

    # 3 targets
    targets = mi.Point3f([3., 0., 3.],
                         [1., 0., -1.],
                         [2.5, 1.5, 2.5])
    # 2x3 = 6 links

    num_samples = int(1e5)
    max_num_paths = int(1e6)
    max_depth = 5

    return ray_trace(scene, sources, targets, num_samples, max_num_paths,
                     max_depth, specular_reflection=True, diffuse_reflection=True,
                     diffraction=False, refraction=False)

def ray_trace_box_two_screens_scene(scattering_coefficient_box):

    scene = load_scene(rt.scene.box_two_screens, merge_shapes=False)
    box = scene.get("box")
    screen_1 = scene.get("screen_1")
    screen_2 = scene.get("screen_2")

    box.radio_material = rt.ITURadioMaterial(
                            name="metal-mat",
                            itu_type="metal",
                            thickness=1.0,
                            scattering_coefficient=scattering_coefficient_box)

    screen_1.radio_material = rt.ITURadioMaterial(name="glass-mat",
                                                  itu_type="glass",
                                                  thickness=0.01,
                                                  scattering_coefficient=0.0)
    screen_2.radio_material = screen_1.radio_material

    # 2 sources
    sources = mi.Point3f([-4., -4],
                         [1., -1.],
                         [2.5, 2.5])

    # 3 targets
    targets = mi.Point3f([4., 0., 4.],
                         [1., 0., -1.],
                         [2.5, 1.5, 2.5])
    # 2x3 = 6 links

    num_samples = int(1e5)
    max_num_paths = int(1e6)
    max_depth = 5

    return ray_trace(scene, sources, targets, num_samples, max_num_paths,
                     max_depth, specular_reflection=True, diffuse_reflection=True,
                     diffraction=False, refraction=True)

def ray_trace_box_one_screen_scene():

    scene = load_scene(rt.scene.box_one_screen, merge_shapes=False)

    sources = mi.Point3f([4., 3],
                         [1., -2],
                         [2, 3])

    targets = mi.Point3f([-4., -3],
                         [1., -1],
                         [2, 4])

    num_samples = int(1e5)
    max_num_paths = int(1e6)
    max_depth = 5

    return ray_trace(scene, sources, targets, num_samples, max_num_paths,
                     max_depth, specular_reflection=True, diffuse_reflection=False,
                     diffraction=True, refraction=True)

def ray_trace_box_knife_scene():

    scene = load_scene(rt.scene.box_knife, merge_shapes=False)

    sources = mi.Point3f([4., 3],
                         [1., -2],
                         [4, 3])

    targets = mi.Point3f([-4., -3],
                         [1., -1],
                         [3, 4])

    num_samples = int(1e5)
    max_num_paths = int(1e6)
    max_depth = 5

    return ray_trace(scene, sources, targets, num_samples, max_num_paths,
                     max_depth, specular_reflection=True, diffuse_reflection=False,
                     diffraction=True, refraction=False)

############################################################
# Unit tests
############################################################

def _panel_scene(panels):
    """Extrude each pair of (x, z) endpoints along y to form two triangles."""
    vertices, faces = [], []
    for panel in panels:
        i = len(vertices)
        vertices.extend((x, y, z) for y in (-2., 2.) for x, z in panel)
        faces.extend([(i, i+1, i+3), (i, i+3, i+2)])
    mesh = mi.Mesh("panels", len(vertices), len(faces))
    params = mi.traverse(mesh)
    params["vertex_positions"] = np.array(vertices, np.float32).ravel()
    params["faces"] = np.array(faces, np.uint32).ravel()
    params.update()
    scene = load_scene()
    mat = rt.RadioMaterial("floor", relative_permittivity=5.)
    obj = rt.SceneObject(mi_mesh=mesh, name="panels", radio_material=mat)
    scene.edit(add=obj)
    return scene


@pytest.mark.parametrize("x,slope,step", [
    (-0.3, 0., 0.),          # Coplanar triangles
    (-0.3, 0.001, 0.),       # Only the left plane
    (0.3, 0.001, 0.),        # Only the right plane
    (-0.001, 0.001, 0.),     # Two distinct reflections near the seam
    (0.001, -0.001, 0.),     # Neither reflection lies on its panel
    (-0.3, 0., 0.002),       # Parallel planes with different offsets
    (-1.00003, 0., 0.002),   # Hits straddle a panel's diagonal
    (-1.00003, 0., 0.0005),  # Only one candidate survives plane hashing
])
def test_reflections_on_adjacent_panels(x, slope, step):
    """A change of triangle during backtracking must respect the plane."""
    scene = _panel_scene([
        ((-2., 0.), (0., 0.)), ((0., step), (2., step + 2*slope))
    ])

    _, _, _, vertices, _, _ = ray_trace(
        scene, mi.Point3f(x, -1., 2.), mi.Point3f(x, 1., 2.),
        num_samples=16384, max_num_paths=64, max_depth=1,
        specular_reflection=True, diffuse_reflection=False,
        diffraction=False, refraction=False)

    # By symmetry each reflection is the midpoint projected onto its plane.
    right = (x + (2. - step)*slope) / (1. + slope**2)
    expected = ([x] if x < 0. else []) + ([right] if right > 0. else [])
    np.testing.assert_allclose(np.sort(vertices[:, 0, 0]), expected,
                               rtol=0., atol=5e-5)
    np.testing.assert_allclose(vertices[:, 0, 1], 0., atol=5e-5)


def test_reflections_on_adjacent_panels_with_gap():
    """The corrected reflection falls in the gap between the panels."""
    scene = _panel_scene([
        ((-2., -0.002), (-0.001, -1e-6)), ((0.001, 0.), (2., 0.))
    ])
    x = 0.0002
    _, _, _, vertices, _, _ = ray_trace(
        scene, mi.Point3f(x, -1., 2.), mi.Point3f(x, 1., 2.),
        num_samples=16384, max_num_paths=64, max_depth=1,
        specular_reflection=True, diffuse_reflection=False,
        diffraction=False, refraction=False)
    # The left plane projects to x > 0.001. The right plane projects to x.
    assert len(vertices) == 0


def test_reflections_on_stepped_floor_and_ceiling():
    """Keep both orders and separate receivers after changing primitives."""
    scene = _panel_scene([
        ((-2., 1.), (0., 1.)), ((0., 1.0006), (2., 1.0006)),
        ((-2., 6.0007), (0., 6.0007)), ((0., 6.0013), (2., 6.0013))
    ])
    _, targets, types, vertices, _, _ = ray_trace(
        scene, mi.Point3f(-0.3, -1., 3.), mi.Point3f(-0.3, [0.8, 1.], 3.),
        num_samples=16384, max_num_paths=64, max_depth=2,
        specular_reflection=True, diffuse_reflection=False,
        diffraction=False, refraction=False)

    # The four physical paths per link hit just the left halves.
    for y in (0.8, 1.):
        sequences = []
        for i in np.where(np.isclose(targets[:, 1], y))[0]:
            z = vertices[i, types[i] == InteractionType.SPECULAR, 2]
            np.testing.assert_allclose(z, np.where(z < 3., 1., 6.0007),
                                       rtol=0., atol=5e-5)
            sequences.append(tuple(np.round(z).astype(int)))
        assert sorted(sequences) == [(1,), (1, 6), (6,), (6, 1)]


def test_reflections_on_stepped_floor_diagonal():
    """Changing the floor image can move the ceiling hit across a diagonal."""
    scene = _panel_scene([
        ((-2., 0.), (0., 0.)), ((0., 0.002), (2., 0.002)),
        ((-2., 5.), (2., 5.))
    ])
    x = 0.39985
    _, _, types, vertices, _, _ = ray_trace(
        scene, mi.Point3f(x, -1., 2.), mi.Point3f(x, 1., 2.),
        num_samples=16384, max_num_paths=64, max_depth=2,
        specular_reflection=True, diffuse_reflection=False,
        diffraction=False, refraction=False)

    # The unfolded vertical distance is 2*(5 - 0.002). Using the left
    # floor instead would give y=0.4, on the other side of y=x.
    assert len(vertices) == 4
    both = types[:, 1] == InteractionType.SPECULAR
    ceiling = vertices[both & (vertices[:, 0, 2] < 2.), 1, :]
    np.testing.assert_allclose(ceiling, [[x, 1. - 6./9.996, 5.]],
                               rtol=0., atol=2e-5)


def test_specular_chains_specular_reflections():
    r"""
    Test paths consisting of specular reflections only
    """

    sources, targets, int_types, vertices, normals, edge_vecs\
        = ray_trace_box_scene(0.0)

    num_paths = int_types.shape[0]
    assert num_paths > 0
    for p in range(num_paths):
        ts = int_types[p]
        vs = vertices[p]
        ns = normals[p]
        es = edge_vecs[p]
        src = sources[p]
        tgt = targets[p]
        valid = check_specular_path(src, tgt, ts, vs, ns, es)
        assert valid

def test_specular_chains_specular_reflections_refractions():
    r"""
    Test paths consisting of specular reflections and refractions only
    """

    sources, targets, int_types, vertices, normals, edge_vecs\
        = ray_trace_box_two_screens_scene(0.0)

    num_paths = int_types.shape[0]
    assert num_paths > 0
    for p in range(num_paths):
        ts = int_types[p]
        vs = vertices[p]
        ns = normals[p]
        src = sources[p]
        tgt = targets[p]
        es = edge_vecs[p]
        v = check_specular_path(src, tgt, ts, vs, ns, es)
        assert v

def test_specular_suffixes():
    r"""
    Test that specular suffixes are valid
    """

    sources, targets, int_types, vertices, normals, edge_vecs\
        = ray_trace_box_two_screens_scene(np.sqrt(0.5))

    num_paths = int_types.shape[0]
    assert num_paths > 0
    max_depth = int_types.shape[1]
    # Depth of the last diffuse reflection
    last_dr = -np.ones(num_paths, dtype='int')
    for p in range(num_paths):
        ts = int_types[p]
        for d in range(max_depth):
            if ts[d] == InteractionType.DIFFUSE:
                last_dr[p] = d

    # Keep only specular suffixes
    # Source of the specular suffix
    source_sf = sources
    for p in range(num_paths):
        if last_dr[p] == -1:
            continue # The path is a specular chain
        ldr = last_dr[p]
        source_sf[p] = vertices[p][ldr]
        d = 0
        for d_sc in range(ldr+1, max_depth):
            int_types[p][d] = int_types[p][d_sc]
            vertices[p][d] = vertices[p][d_sc]
            normals[p][d] = normals[p][d_sc]
            edge_vecs[p][d] = edge_vecs[p][d_sc]
            d += 1
        while d < max_depth:
            int_types[p][d] = InteractionType.NONE
            d += 1

    # Test specular suffixes
    for p in range(num_paths):
        ts = int_types[p]
        if ts[0] == InteractionType.NONE:
            continue # Skip empty suffixes
        vs = vertices[p]
        ns = normals[p]
        src = source_sf[p]
        tgt = targets[p]
        es = edge_vecs[p]
        v = check_specular_path(src, tgt, ts, vs, ns, es)
        assert v

def test_specular_chains_diffraction_1():
    r"""
    Test paths consisting of specular reflections, refractions, and diffraction.
    Only edge diffraction is tested.
    """

    sources, targets, int_types, vertices, normals, edge_vecs\
        = ray_trace_box_one_screen_scene()

    num_paths = int_types.shape[0]
    assert num_paths > 0
    for p in range(num_paths):
        ts = int_types[p]
        vs = vertices[p]
        ns = normals[p]
        es = edge_vecs[p]
        src = sources[p]
        tgt = targets[p]
        valid = check_specular_path(src, tgt, ts, vs, ns, es)
        assert valid

def test_specular_chains_diffraction_2():
    r"""
    Test paths consisting of specular reflections and diffraction with wedge
    diffraction.
    """

    sources, targets, int_types, vertices, normals, edge_vecs\
        = ray_trace_box_knife_scene()

    num_paths = int_types.shape[0]
    assert num_paths > 0
    for p in range(num_paths):
        ts = int_types[p]
        vs = vertices[p]
        ns = normals[p]
        es = edge_vecs[p]
        src = sources[p]
        tgt = targets[p]
        valid = check_specular_path(src, tgt, ts, vs, ns, es)
        assert valid

@pytest.mark.parametrize("lit_region", [True, False])
def test_diffraction_lit_region_flag(lit_region):
    """
    Test the diffraction lit region flag
    """

    EXPECTED_NUM_PATHS = {True : 3, False : 1}

    scene = load_scene(rt.scene.simple_wedge)

    cand_gen = SBCandidateGenerator()
    im = ImageMethod()

    sources = mi.Point3f([-10, -10, 0])
    targets = mi.Point3f([[10, -15, 9],
                          [5, -2, 10],
                          [0, 0, 0]])

    paths = cand_gen(scene.mi_scene, sources, targets,
                     samples_per_src=10**3,
                     max_num_paths_per_src=10**2,
                     max_depth=1,
                     los=False,
                     specular_reflection=False,
                     diffuse_reflection=False,
                     diffraction=True,
                     edge_diffraction=False,
                     refraction=False,
                     seed=42)
    paths.shrink()
    paths = im(scene.mi_scene,
               paths,
               diffraction=True,
               diffraction_lit_region=lit_region,
               src_positions=sources,
               tgt_positions=targets)
    paths.discard_invalid()
    num_paths = paths.buffer_size

    assert num_paths == EXPECTED_NUM_PATHS[lit_region]

@pytest.mark.parametrize("lit_region", [True, False])
def test_edge_diffraction_simple(lit_region):
    """
    Test that all paths are found in a simple setup with max_depth = 1
    """

    EXPECTED_NUM_PATHS = {True : 8, False : 4}

    scene = load_scene(rt.scene.box_one_screen, merge_shapes=False)

    sources = mi.Point3f([-2., 2],
                         [2.,  2],
                         [2, 4])

    targets = mi.Point3f([-2., 2],
                         [-2., -2],
                         [1, 3])

    cand_gen = SBCandidateGenerator()
    im = ImageMethod()

    paths = cand_gen(scene.mi_scene, sources, targets,
                     samples_per_src=10**3,
                     max_num_paths_per_src=10**2,
                     max_depth=1,
                     los=False,
                     specular_reflection=False,
                     diffuse_reflection=False,
                     diffraction=True,
                     edge_diffraction=True,
                     refraction=False,
                     seed=42)
    paths.shrink()
    paths = im(scene.mi_scene,
               paths,
               diffraction=True,
               diffraction_lit_region=lit_region,
               src_positions=sources,
               tgt_positions=targets)
    paths.discard_invalid()

    num_paths = paths.buffer_size
    assert num_paths == EXPECTED_NUM_PATHS[lit_region]
