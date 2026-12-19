# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Paths component tensor construction."""

# These tests intentionally exercise Paths internal state and methods.
# pylint: disable=protected-access

from types import SimpleNamespace

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest

from sionna.rt import (
    InteractionType,
    INVALID_PRIMITIVE,
    INVALID_SHAPE,
    Paths,
)
from sionna.rt.path_solvers.paths_buffer import PathsBuffer


def make_component_paths(synthetic_array, depth_dim_size):
    """Construct a deterministic Paths object with a real PathsBuffer."""

    num_tx = 2
    num_rx = 2

    tx_array_size = 1 if synthetic_array else 2
    rx_array_size = 1 if synthetic_array else 2

    if synthetic_array:
        pairs = [
            (0, 0), (0, 0), (0, 1),
            (1, 0), (1, 0), (1, 1), (0, 1),
        ]
    else:
        pairs = [
            (0, 0), (0, 0), (1, 2),
            (2, 1), (2, 1), (3, 3), (0, 2),
        ]

    total_paths = len(pairs)

    source_indices = mi.UInt([src for src, _ in pairs])
    target_indices = mi.UInt([tgt for _, tgt in pairs])

    # Match the path-index calculation in Paths.__init__.
    num_src = num_tx * tx_array_size
    num_tgt = num_rx * rx_array_size

    src_tgt_id = target_indices * num_src + source_indices
    num_paths_per_pair = dr.zeros(mi.UInt, num_src * num_tgt)

    path_indices = dr.scatter_inc(
        num_paths_per_pair, src_tgt_id
    )
    dr.eval(path_indices, num_paths_per_pair)

    max_num_paths = dr.max(num_paths_per_pair)[0]

    buffer = PathsBuffer(
        total_paths, depth_dim_size, diffraction=False
    )

    active = dr.full(mi.Bool, True, total_paths)
    path_values = dr.arange(mi.UInt, total_paths)

    # Populate each interaction depth with distinguishable values.
    for depth_value in range(1, depth_dim_size + 1):
        depth = dr.full(mi.UInt, depth_value, total_paths)

        buffer.set_interaction_type(
            depth,
            dr.full(
                mi.UInt, InteractionType.SENSING, total_paths
            ),
            active,
        )

        buffer.set_shape(
            depth, path_values + depth_value * 10, active
        )

        buffer.set_primitive(
            depth, path_values + depth_value * 20, active
        )

        buffer.set_vertex(
            depth,
            mi.Point3f(
                dr.arange(mi.Float, total_paths) + depth_value,
                dr.full(
                    mi.Float, depth_value + 0.25, total_paths
                ),
                dr.full(
                    mi.Float, -depth_value, total_paths
                ),
            ),
            active,
        )

    antenna_array = SimpleNamespace(
        array_size=2,
        antenna_pattern=SimpleNamespace(patterns=[None, None]),
    )

    paths = Paths.__new__(Paths)

    paths._paths_buffer = buffer
    paths._num_tx = num_tx
    paths._num_rx = num_rx
    paths._eff_tx_array_size = tx_array_size
    paths._eff_rx_array_size = rx_array_size
    paths._synthetic_array = synthetic_array

    paths._tx_array = antenna_array
    paths._rx_array = antenna_array

    paths._tx_ind = source_indices // tx_array_size
    paths._rx_ind = target_indices // rx_array_size

    paths._tx_ant_ind = source_indices % tx_array_size
    paths._rx_ant_ind = target_indices % rx_array_size

    paths._path_ind = path_indices
    paths._max_num_paths = max_num_paths

    return paths


def make_reference_components(paths):
    """Build expected component tensors using the original index formula."""

    buffer = paths._paths_buffer

    depth_size = buffer.depth_dim_size
    total_paths = buffer.buffer_size

    num_tx = paths._num_tx
    num_rx = paths._num_rx

    tx_array_size = paths._eff_tx_array_size
    rx_array_size = paths._eff_rx_array_size

    synthetic = paths._synthetic_array

    if synthetic:
        num_rx_patterns = 1
        num_tx_patterns = 1
        tensor_shape = [
            depth_size, num_rx, num_tx, int(paths._max_num_paths)
        ]
    else:
        num_rx_patterns = len(paths._rx_array.antenna_pattern.patterns)
        num_tx_patterns = len(paths._tx_array.antenna_pattern.patterns)

        tensor_shape = [
            depth_size,
            num_rx,
            num_rx_patterns,
            rx_array_size,
            num_tx,
            num_tx_patterns,
            tx_array_size,
            int(paths._max_num_paths),
        ]

    max_paths = int(paths._max_num_paths)

    f1 = max_paths
    f2 = tx_array_size * f1
    f3 = num_tx_patterns * f2
    f4 = num_tx * f3
    f5 = rx_array_size * f4
    f6 = num_rx_patterns * f5
    f7 = num_rx * f6

    expected_interactions = np.full(
        tensor_shape, int(InteractionType.NONE), dtype=np.uint32
    )
    expected_shapes = np.full(
        tensor_shape, INVALID_SHAPE, dtype=np.uint32
    )
    expected_primitives = np.full(
        tensor_shape, INVALID_PRIMITIVE, dtype=np.uint32
    )
    expected_vertices = np.zeros(
        tensor_shape + [3], dtype=np.float32
    )

    interaction_values = (
        buffer.interaction_types.array.numpy().reshape(-1)
    )
    shape_values = buffer.shapes.array.numpy().reshape(-1)
    primitive_values = buffer.primitives.array.numpy().reshape(-1)

    vertex_x = buffer.vertices_x.array.numpy().reshape(-1)
    vertex_y = buffer.vertices_y.array.numpy().reshape(-1)
    vertex_z = buffer.vertices_z.array.numpy().reshape(-1)

    path_indices = paths._path_ind.numpy()
    tx_indices = paths._tx_ind.numpy()
    rx_indices = paths._rx_ind.numpy()
    tx_ant_indices = paths._tx_ant_ind.numpy()
    rx_ant_indices = paths._rx_ant_ind.numpy()

    interactions_flat = expected_interactions.reshape(-1)
    shapes_flat = expected_shapes.reshape(-1)
    primitives_flat = expected_primitives.reshape(-1)
    vertices_flat = expected_vertices.reshape(-1)

    for path_index in range(total_paths):
        path_scatter = (
            int(path_indices[path_index])
            + int(tx_ant_indices[path_index]) * f1
            + int(tx_indices[path_index]) * f3
            + int(rx_ant_indices[path_index]) * f4
            + int(rx_indices[path_index]) * f6
        )

        # The production implementation scatters each path into
        # every receive-pattern and transmit-pattern combination.
        for rx_pattern in range(num_rx_patterns):
            for tx_pattern in range(num_tx_patterns):
                pattern_path_scatter = (
                    path_scatter
                    + rx_pattern * f5
                    + tx_pattern * f2
                )

                for depth_index in range(depth_size):
                    source_offset = (
                        path_index * depth_size + depth_index
                    )
                    scatter_index = (
                        pattern_path_scatter + depth_index * f7
                    )

                    interactions_flat[scatter_index] = (
                        interaction_values[source_offset]
                    )
                    shapes_flat[scatter_index] = (
                        shape_values[source_offset]
                    )
                    primitives_flat[scatter_index] = (
                        primitive_values[source_offset]
                    )

                    vertices_flat[scatter_index * 3] = (
                        vertex_x[source_offset]
                    )
                    vertices_flat[scatter_index * 3 + 1] = (
                        vertex_y[source_offset]
                    )
                    vertices_flat[scatter_index * 3 + 2] = (
                        vertex_z[source_offset]
                    )

    if not synthetic:
        final_shape = [
            depth_size,
            num_rx,
            num_rx_patterns * rx_array_size,
            num_tx,
            num_tx_patterns * tx_array_size,
            max_paths,
        ]

        expected_interactions = expected_interactions.reshape(final_shape)
        expected_shapes = expected_shapes.reshape(final_shape)
        expected_primitives = expected_primitives.reshape(final_shape)
        expected_vertices = expected_vertices.reshape(final_shape + [3])

    return (
        expected_interactions,
        expected_shapes,
        expected_primitives,
        expected_vertices,
    )


@pytest.mark.parametrize("synthetic_array", [True, False])
@pytest.mark.parametrize("depth_dim_size", [1, 2, 3])
def test_build_paths_components_matches_reference(
    synthetic_array, depth_dim_size
):
    """Flattened indexing must preserve the original scatter results."""

    paths = make_component_paths(
        synthetic_array, depth_dim_size
    )

    expected = make_reference_components(paths)

    paths._build_paths_components()

    actual = (
        paths._interactions.numpy(),
        paths._shapes.numpy(),
        paths._primitives.numpy(),
        paths._vertices.numpy(),
    )

    names = ("interactions", "shapes", "primitives", "vertices")

    for name, expected_tensor, actual_tensor in zip(
        names, expected, actual
    ):
        np.testing.assert_array_equal(
            actual_tensor,
            expected_tensor,
            err_msg=f"Mismatch in {name}",
        )
