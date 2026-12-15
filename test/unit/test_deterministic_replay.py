# SPDX-License-Identifier: Apache-2.0
"""Test deterministic replay without depending on CPU-specific tie breaking."""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest

from sionna import rt
from sionna.rt.constants import InteractionType
from sionna.rt.path_solvers import SBDeterministicCandidateGenerator
from sionna.rt.path_solvers.sb_deterministic import (
    UINT32_MAX,
    compute_thread_has_output,
)


@pytest.mark.parametrize("failure", ["miss", "different_shape"])
def test_replay_preserves_hit(failure):
    """A partial packet can miss or select another coplanar surface."""
    if dr.backend_v(mi.Float) != dr.JitBackend.LLVM:
        pytest.skip("Models coherent LLVM traversal")

    scene = rt.load_scene(rt.scene.simple_reflector)
    other = rt.load_scene(rt.scene.simple_reflector)

    class MaskSensitiveScene:
        """Simulate a change of hit when the active mask changes."""

        ray_test = scene.mi_scene.ray_test

        def ray_intersect(self, ray, *, coherent, ray_flags, active):
            # Model a single coherent packet with a mask-sensitive tie.
            target = scene
            if coherent and not dr.all(active):
                if failure == "miss":
                    active = mi.Bool(False)
                else:
                    target = other
            return target.mi_scene.ray_intersect(
                ray, coherent=coherent, ray_flags=ray_flags, active=active
            )

    with dr.scoped_set_flag(dr.JitFlag.SymbolicLoops, False):
        paths = SBDeterministicCandidateGenerator()(
            MaskSensitiveScene(),
            mi.Point3f(0, 0, 0.25),
            mi.Point3f(0.25, 0, 0.25),
            samples_per_src=16,
            max_num_paths_per_src=8,
            max_depth=1,
            los=False,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=False,
            diffraction=False,
            edge_diffraction=False,
        )
        paths.shrink()

    expected = mi.ShapePtr(scene.mi_scene.shapes()[0])
    assert paths.buffer_size == 1
    assert paths.interaction_types.array[0] == InteractionType.SPECULAR
    assert paths.shapes.array[0] == dr.reinterpret_array(mi.UInt, expected)[0]


def test_replay_mask_handles_tail_and_non_specular_offsets():
    """Only the first and final groups have output. The last is partial."""
    offsets = np.full((2, 35, 3), UINT32_MAX, dtype=np.uint32)
    offsets[0, 2, 0] = 0
    offsets[1, 34, 2] = 0x80000001
    mask = compute_thread_has_output(mi.UInt32(offsets.ravel()), 35, 3, 2)
    if dr.backend_v(mi.Float) == dr.JitBackend.LLVM:
        expected = [True] * 16 + [False] * 16 + [True] * 3
    else:
        expected = [idx in (2, 34) for idx in range(35)]
    np.testing.assert_array_equal(mask.numpy(), expected)
