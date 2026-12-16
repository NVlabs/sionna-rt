# SPDX-License-Identifier: Apache-2.0
"""Regression tests for NVlabs/sionna-rt issue 88.

To regenerate each pair of coefficient columns, use mpmath 1.3.0
at 70 decimal digits, with the square root on the principal branch.
Let H(t) = sqrt(pi) z exp(z*z) erfc(z) for z = sqrt(i) t.
For y on [-1/2, 1/2], fit the following complex functions with
mp.chebyfit(fn, [-mp.mpf('0.5'), mp.mpf('0.5')], 14).

* low: H(y+1/2)/(y+1/2)
* mid: H(y+3/2)
* high: (Re(H(2/sqrt(q)))-1)/q**2 + i Im(H(2/sqrt(q)))/q, q=y+1/2

Print each pair in descending order as signed scientific notation
with ten digits after the decimal point. No fitting occurs at runtime.
"""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest
from scipy.special import erfcx, roots_laguerre

from sionna.rt.utils import f_utd


def reference_gradient(xs):
    """Integrate the derivative directly, avoiding cancellation at large x."""
    x = xs.astype(np.float64)[:, None]
    t, w = roots_laguerre(96)
    return ((-0.5j * t / x**2) * (1 - 1j * t / x) ** (-1.5)) @ w


@pytest.mark.parametrize("mode", ["forward", "reverse"])
@pytest.mark.parametrize(
    "xs",
    [
        [4, 4.125, 8, 16, 31.99],
        [32, 100, 512, 1024, 2048, 4096],
        [4e6, 46415888, 62666572],
    ],
    ids=["middle", "large", "stress"],
)
def test_utd_derivative(xs, mode):
    """Check real and imaginary derivatives separately at nonzero slopes."""
    xs = np.array(xs, dtype=np.float32)
    ref = reference_gradient(xs)
    for part, expected in [(dr.real, ref.real), (dr.imag, ref.imag)]:
        x = mi.Float(xs)
        dr.enable_grad(x)
        y = part(f_utd(x))
        if mode == "forward":
            dr.forward(x)
            result = dr.grad(y)
        else:
            dr.backward(y)
            result = dr.grad(x)
        np.testing.assert_allclose(
            np.array(result), expected, rtol=1e-4, atol=0
        )


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_utd_small_and_joins(mode):
    """Test both neighbors at each join and a set of tiny positive inputs."""
    cuts = np.array([1.0, 4.0], dtype=np.float32)
    xs = np.unique(
        np.concatenate(
            [
                np.geomspace(1e-12, 4.0, 513).astype(np.float32),
                np.nextafter(cuts, np.float32(0)),
                cuts,
                np.nextafter(cuts, np.float32(5)),
            ]
        )
    )
    u = xs.astype(np.float64)
    z = np.sqrt(1j * u)
    f = np.sqrt(np.pi) * z * erfcx(z)
    # This identity is accurate here in double precision, but loses
    # significance at large arguments. Those use quadrature above.
    g = (0.5 / u + 1j) * f - 1j
    assert np.array(f_utd(mi.Float(0)))[0] == 0
    if mode == "forward":
        x = mi.Float(xs)
        dr.enable_grad(x)
        y = f_utd(x)
        dr.forward(x)
        np.testing.assert_allclose(np.array(y), f, rtol=2e-6, atol=0)
        slope = np.array(dr.grad(y))
    else:
        components = []
        for part in (dr.real, dr.imag):
            x = mi.Float(xs)
            dr.enable_grad(x)
            dr.backward(part(f_utd(x)))
            components.append(np.array(dr.grad(x)))
        slope = components[0] + 1j * components[1]
    np.testing.assert_allclose(slope, g, rtol=5e-6, atol=0)


def test_utd_values_across_scales():
    """Check the direct approximation against scaled erfc on a mixed batch."""
    xs = np.geomspace(1e-12, 1e9, 1537).astype(np.float32)
    z = np.sqrt(1j * xs.astype(np.float64))
    expected = np.sqrt(np.pi) * z * erfcx(z)
    actual = np.array(f_utd(mi.Float(xs)))
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0)
