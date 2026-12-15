# SPDX-License-Identifier: Apache-2.0
"""Exercise the default symbolic, multi-bounce replay with real geometry."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest

from sionna import rt
from sionna.rt.path_solvers import sb_deterministic as sb


def test_symbolic_replay_matches_full_traversal(monkeypatch):
    """Check the stored hits even when the total path count is correct."""
    if dr.backend_v(mi.Float) != dr.JitBackend.LLVM:
        pytest.skip("This test covers CPU coherent traversal")

    # The boxes share their bottom faces with the floor of the room.
    boxes = "".join(
        f"""
        <shape type="cube">
            <boolean name="face_normals" value="true"/>
            <transform name="to_world">
                <scale value="0.5"/>
                <translate x="{x}" y="{y}" z="0.5"/>
            </transform>
            <ref id="box" name="bsdf"/>
        </shape>"""
        for x in (-3, -1, 1, 3)
        for y in (-0.9, 0.9)
    )
    scene = rt.load_scene_from_string(
        f"""
        <scene version="2.1.0">
            <bsdf type="itu-radio-material" id="box">
                <string name="type" value="wood"/>
                <float name="thickness" value="0.1"/>
            </bsdf>
            <bsdf type="itu-radio-material" id="wall">
                <string name="type" value="concrete"/>
                <float name="thickness" value="0.1"/>
            </bsdf>
            <shape type="cube">
                <boolean name="face_normals" value="true"/>
                <transform name="to_world">
                    <scale x="5" y="2" z="1.25"/>
                    <translate z="1.25"/>
                </transform>
                <ref id="wall" name="bsdf"/>
            </shape>
            {boxes}
        </scene>""",
        remove_duplicate_vertices=True,
    )
    scene.frequency = 5.25e9
    tx, rx = mi.Point3f(0, 0, 2.2), mi.Point3f(0.2, 0.2, 1.25)
    dr.make_opaque(tx, rx)
    original = sb.compute_thread_has_output
    offsets = []

    def run(full):
        def mask(output_offset, num_samples, num_targets, max_depth):
            offsets.append(output_offset)
            if full:
                return None
            return original(output_offset, num_samples, num_targets, max_depth)

        monkeypatch.setattr(sb, "compute_thread_has_output", mask)
        with dr.scoped_set_flag(dr.JitFlag.SymbolicLoops, True):
            paths = sb.SBDeterministicCandidateGenerator()(
                scene.mi_scene,
                tx,
                rx,
                samples_per_src=1024,
                max_num_paths_per_src=32768,
                max_depth=4,
                los=False,
                specular_reflection=True,
                diffuse_reflection=False,
                refraction=True,
                diffraction=False,
                edge_diffraction=False,
                seed=1,
            )
            paths.schedule()
            dr.eval()
            paths.shrink()
            return {
                name: np.array(getattr(paths, name))
                for name in (
                    "source_indices",
                    "target_indices",
                    "valid",
                    "interaction_types",
                    "shapes",
                    "primitives",
                    "vertices_x",
                    "vertices_y",
                    "vertices_z",
                    "probs",
                )
            }

    replay, full = run(False), run(True)
    np.testing.assert_array_equal(
        np.asarray(offsets[0]), np.asarray(offsets[1])
    )

    # Exercise both fully skipped and partially selected groups, at depth >1.
    chosen = np.asarray(offsets[0]).reshape(4, 1024) != sb.UINT32_MAX
    selected = chosen.any(axis=0).reshape(-1, 16).sum(axis=1)
    assert (selected == 0).any() and ((selected > 0) & (selected < 16)).any()
    assert chosen[1:].any()
    assert full["interaction_types"].any(axis=1).all()
    for name in full:
        np.testing.assert_array_equal(replay[name], full[name], err_msg=name)
