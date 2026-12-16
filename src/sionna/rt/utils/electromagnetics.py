#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""EM utilities of Sionna RT"""

import drjit as dr
import mitsuba as mi
from typing import Tuple
from scipy.constants import epsilon_0

from .misc import complex_sqrt
from .complex import cpx_mul


def complex_relative_permittivity(
    eta_r: mi.Float,
    sigma: mi.Float,
    omega: mi.Float
) -> mi.Complex2f:
    r"""
    Computes the complex relative permittivity of a material
    as defined in :eq:`eta`

    :param eta_r: Real component of the relative permittivity
    :param sigma: Conductivity [S/m]
    :param omega: Angular frequency [rad/s]
    """

    eta_i = sigma*dr.rcp(omega*epsilon_0)
    eta = mi.Complex2f(eta_r, -eta_i)
    return eta

def fresnel_reflection_coefficients_simplified(
    cos_theta: mi.Float,
    eta: mi.Complex2f
) -> Tuple[mi.Complex2f, mi.Complex2f]:
    # pylint: disable=line-too-long
    r"""
    Computes the Fresnel transverse electric and magnetic reflection
    coefficients assuming an incident wave propagating in vacuum :eq:`fresnel_vac`

    :param cos_theta: Cosine of the angle of incidence
    :param eta:  Complex-valued relative permittivity of the medium upon which the wave is incident

    :return: Transverse electric :math:`r_{\perp}` and magnetic :math:`r_{\parallel}` Fresnel reflection coefficients
    """

    sin_theta_sqr = 1. - cos_theta*cos_theta # sin^2(theta)
    a = complex_sqrt(eta - sin_theta_sqr)

    # TE coefficient
    r_te = (cos_theta - a)*dr.rcp(cos_theta + a)

    # TM coefficient
    r_tm = (eta*cos_theta - a)*dr.rcp(eta*cos_theta + a)

    return r_te, r_tm

def itu_coefficients_single_layer_slab(
    cos_theta: mi.Float,
    eta: mi.Complex2f,
    d: mi.Float,
    wavelength: mi.Float
    ) -> Tuple[mi.Complex2f, mi.Complex2f, mi.Complex2f, mi.Complex2f]:
    # pylint: disable=line-too-long
    r"""
    Computes the single-layer slab Fresnel transverse electric and
    magnetic reflection and refraction coefficients assuming the incident wave
    propagates in vacuum using recommendation ITU-R P.2040-4 :cite:p:`ITURP20404`

    More precisely, this function implements equations (43) and (44) from
    :cite:p:`ITURP20404`.

    :param cos_theta: Cosine of the angle of incidence
    :param eta: Complex-valued relative permittivity of the medium upon which the wave is incident
    :param d: Thickness of the slab [m]
    :param wavelength:  Wavelength [m]

    :return: Transverse electric reflection coefficient :math:`R_{eTE}`, transverse magnetic reflection coefficient :math:`R_{eTM}`, transverse electric refraction coefficient :math:`T_{eTE}`, and transverse magnetic refraction coefficient :math:`T_{eTM}`
    """

    # sin^2(theta)
    sin_theta_sqr = 1. - dr.square(cos_theta)

    # Compute `q` - Equation (44)
    q = dr.two_pi*d*dr.rcp(wavelength)*complex_sqrt(eta - sin_theta_sqr)

    # Simplified Fresnel coefficients - Equations (37a) and (37b)
    r_te_p, r_tm_p = fresnel_reflection_coefficients_simplified(cos_theta, eta)
    # Squared Fresnel coefficients
    r_te_p_sqr = dr.square(r_te_p)
    r_tm_p_sqr = dr.square(r_tm_p)

    # exp(-jq) and exp(-j2q)
    exp_j_q = dr.exp(mi.Complex2f(0., -1.)*q)
    exp_j_2q = dr.exp(mi.Complex2f(0., -2.)*q)

    # Denominator of Fresnel coefficient
    denom_te = 1. - r_te_p_sqr*exp_j_2q
    inv_denom_te = dr.rcp(denom_te)
    denom_tm = 1. - r_tm_p_sqr*exp_j_2q
    inv_denom_tm = dr.rcp(denom_tm)

    # Reflection coefficients - Equation (43a)
    r_te = r_te_p*(1. - exp_j_2q)*inv_denom_te
    r_tm = r_tm_p*(1. - exp_j_2q)*inv_denom_tm
    # Transmission coefficient - Equation (43b)
    t_te = (1. - r_te_p_sqr)*exp_j_q*inv_denom_te
    t_tm = (1. - r_tm_p_sqr)*exp_j_q*inv_denom_tm

    return r_te, r_tm, t_te, t_tm

def fresnel(x: mi.Float) -> mi.Complex2f:
    # pylint: disable=line-too-long
    r"""
    Computes the complex-valued Fresnel integral

    The complex-valued Fresnel integral is defined as:

    .. math::
        :label: fresnel_integral

        F_c(x) = \int_0^{\sqrt{\frac{2x}{\pi}}} \exp\left(j\frac{\pi s^2}{2}\right)ds = C(x) + jS(x)

    This function computes an approximation of this integral as described in
    Section 2.7 of :cite:p:`ITURP52615`. It has sufficient accuracy for most
    purposes. Note that we let the upper limit of the integral be
    :math:`\sqrt{2x/\pi}` instead of :math:`x`, which is different from the definition
    in :cite:p:`ITURP52615`. Thus, evaluating :math:`F_c(x)` corresponds to
    :math:`F_c(\sqrt{2x/\pi})` in the classical definition.

    :param x: Argument of the Fresnel integral

    :return: Complex-valued Fresnel integral
    """

    # Define Boersma coefficients
    a = [
        +1.595769140,
        -0.000001702,
        -6.808568854,
        -0.000576361,
        +6.920691902,
        -0.016898657,
        -3.050485660,
        -0.075752419,
        +0.850663781,
        -0.025639041,
        -0.150230960,
        +0.034404779
    ]

    b = [
        -0.000000033,
        +4.255387524,
        -0.000092810,
        -7.780020400,
        -0.009520895,
        +5.075161298,
        -0.138341947,
        -1.363729124,
        -0.403349276,
        +0.702222016,
        -0.216195929,
        +0.019547031
    ]

    c = [
        +0.000000000,
        -0.024933975,
        +0.000003936,
        +0.005770956,
        +0.000689892,
        -0.009497136,
        +0.011948809,
        -0.006748873,
        +0.000246420,
        +0.002102967,
        -0.001217930,
        +0.000233939
    ]

    d = [
        +0.199471140,
        +0.000000023,
        -0.009351341,
        +0.000023006,
        +0.004851466,
        +0.001903218,
        -0.017122914,
        +0.029064067,
        -0.027928955,
        +0.016497308,
        -0.005598515,
        +0.000838386
    ]

    # Only consider positive arguments of nu due to symmetry
    # See Eq. (10a,10b)
    x_pos = x>0
    x = dr.abs(x)

    # Eq. (8a, 8b)
    # We treat both cases simultaneously by using a single argument
    cond = x<4
    arg = dr.select(cond, x/4, 4*dr.rcp(x))

    # Unrolling the loop evaluation of a polynomial speeds up the computation
    r_part = 0
    i_part = 0
    arg_pow_n = mi.Float(1)
    r_part += dr.select(cond, a[0], c[0]) * arg_pow_n
    i_part -= dr.select(cond, b[0], d[0]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[1], c[1]) * arg_pow_n
    i_part -= dr.select(cond, b[1], d[1]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[2], c[2]) * arg_pow_n
    i_part -= dr.select(cond, b[2], d[2]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[3], c[3]) * arg_pow_n
    i_part -= dr.select(cond, b[3], d[3]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[4], c[4]) * arg_pow_n
    i_part -= dr.select(cond, b[4], d[4]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[5], c[5]) * arg_pow_n
    i_part -= dr.select(cond, b[5], d[5]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[6], c[6]) * arg_pow_n
    i_part -= dr.select(cond, b[6], d[6]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[7], c[7]) * arg_pow_n
    i_part -= dr.select(cond, b[7], d[7]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[8], c[8]) * arg_pow_n
    i_part -= dr.select(cond, b[8], d[8]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[9], c[9]) * arg_pow_n
    i_part -= dr.select(cond, b[9], d[9]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[10], c[10]) * arg_pow_n
    i_part -= dr.select(cond, b[10], d[10]) * arg_pow_n

    arg_pow_n *= arg
    r_part += dr.select(cond, a[11], c[11]) * arg_pow_n
    i_part -= dr.select(cond, b[11], d[11]) * arg_pow_n

    arg_sqrt = dr.sqrt(arg)
    r_part *= arg_sqrt
    i_part *= arg_sqrt

    sin_arg, cos_arg = dr.sincos(x)

    f_r, f_i = cpx_mul([cos_arg, sin_arg], [r_part, i_part])

    c = dr.select(cond, f_r, f_r+0.5)
    s = dr.select(cond, f_i, f_i+0.5)

    # Change sign if needed
    #  Eq. (10a,10b)
    c = dr.select(x_pos, c, -c)
    s = dr.select(x_pos, s, -s)

    return mi.Complex2f(c, s)

def f_utd(x: mi.Float) -> mi.Complex2f:
    # pylint: disable=line-too-long
    r"""Computes the UTD transition function

    The UTD transition function is defined as:

    .. math::
        F(x) = \sqrt{\frac{\pi x}{2}} e^{jx}\left(1+j-2jF_c^*(x) \right)

    where :math:`F_c^*(x)` is the complex conjugate of the Fresnel integral :eq:`fresnel_integral`.

    :param x: Argument of the UTD transition function. Must satisfy :math:`x \ge 0`.

    :return: Real and imaginary parts of the UTD transition function

    Example
    -------
    The following code snippet produces a visualization of the magnitude and phase of
    the UTD transition function which matches that of Fig. 6 in :cite:p:`Kouyoumjian74`.

    .. code-block:: Python

        import numpy as np
        import matplotlib.pyplot as plt
        import drjit as dr
        import mitsuba as mi
        from sionna.rt.utils import f_utd, cpx_convert

        x = np.logspace(-3, 1, 1000)
        y = cpx_convert(f_utd(mi.Float(x)), "numpy")
        fig, ax1 = plt.subplots(figsize=(10, 6.5))

        # Plot magnitude with label
        mag_line, = ax1.semilogx(x, np.abs(y), "k-", label="Magnitude")
        ax1.set_ylabel("Magnitude")

        # Create second y-axis
        ax2 = plt.twinx()

        # Plot phase with label
        phase_line, = ax2.semilogx(x, np.angle(y, deg=True), "r--", label="Phase")
        ax2.set_ylabel("Phase (deg)")

        # Combine lines from both axes for the legend
        lines = [mag_line, phase_line]
        labels = [line.get_label() for line in lines]

        # Add legend with both lines
        ax1.legend(lines, labels, loc='upper center', frameon=True, ncol=2)

        # Set title and x label
        plt.title(r"UTD Transition Function $F(x)$")
        ax1.set_xlabel("x")

        # Adjust limits and ticks
        ax1.set_xlim(x.min(), x.max())
        ax1.set_ylim(np.abs(y).min(), np.abs(y).max())
        ax2.set_ylim(np.angle(y, deg=True).min(), np.angle(y, deg=True).max())
        ax1.set_yticks(np.linspace(0, 1, 6))
        ax2.set_yticks(np.linspace(0, 50, 11))

        plt.show()

    .. figure:: ../figures/f_utd.png

    """
    # Evaluate F directly. Forming it from the Fresnel integral subtracts
    # nearly equal O(1) terms in the derivative at large x.
    #
    # With r = sqrt(x), q = 4/x, fit degree-13 polynomials on [-.5, .5]
    # in r-.5, r-1.5 and q-.5, respectively. The first fit factors out
    # the square-root singularity. The last factors out the known decay
    # of both components, including the O(x^-3) real derivative.
    # Coefficient pairs are in descending order, real part first.
    low = (  # F/r for x < 1
        (+1.5300368399e-04, -6.9820988758e-06),
        (-3.1104937173e-04, +2.9290617622e-04),
        (-8.2871307049e-06, -1.1374901960e-03),
        (+1.9372192492e-03, +2.2178111645e-03),
        (-7.1894051528e-03, -1.0636173828e-03),
        (+1.4633537393e-02, -9.0920031236e-03),
        (-1.2108176543e-02, +3.6898218303e-02),
        (-3.0307090992e-02, -7.6991761367e-02),
        (+1.4429767930e-01, +8.0874521709e-02),
        (-3.0312457097e-01, +5.0484570853e-02),
        (+3.5374857764e-01, -3.8598648522e-01),
        (-7.5905134736e-02, +7.9924236900e-01),
        (-5.4102716032e-01, -9.3024405093e-01),
        (+1.0697559491e+00, +5.4102716032e-01),
    )
    mid = (  # F for 1 <= x < 4
        (+7.0257079384e-06, -5.6353810157e-06),
        (-8.4422909839e-06, +2.6349771095e-05),
        (-2.7845679090e-05, -7.4372649033e-05),
        (+1.8220638908e-04, +1.3500291700e-04),
        (-6.1850984984e-04, -4.6103840848e-05),
        (+1.4427875933e-03, -7.5383946762e-04),
        (-2.1084148541e-03, +3.4793304361e-03),
        (+1.2881786901e-04, -9.6168877843e-03),
        (+1.0272390498e-02, +1.8689802989e-02),
        (-3.6882705135e-02, -2.3684266556e-02),
        (+8.1638851345e-02, +7.8763392083e-03),
        (-1.2737010766e-01, +4.6463175298e-02),
        (+1.3524644688e-01, -1.2810202665e-01),
        (+9.2179675249e-01, +1.5976157382e-01),
    )
    high = (  # (Re(F)-1)/q^2 and Im(F)/q for x >= 4
        (-1.3355233349e-02, +7.9156658874e-04),
        (+2.0621005087e-02, -6.7417581294e-03),
        (-7.9279800189e-03, +8.3778707734e-03),
        (-4.9375343899e-03, -2.0979376673e-03),
        (+8.8379405370e-03, -3.2908030135e-03),
        (-8.9975572913e-03, +5.2919752696e-03),
        (+7.1453326142e-03, -5.6905926462e-03),
        (-2.7067517995e-03, +4.1066694917e-03),
        (-3.3934410782e-03, +1.7827928301e-04),
        (+8.9357065087e-03, -6.5801998201e-03),
        (-1.0605042151e-02, +1.2351855725e-02),
        (+3.9196855078e-03, -9.7732815000e-03),
        (+1.5391464241e-02, -2.0717039419e-02),
        (-4.2004535582e-02, +1.1891777463e-01),
    )

    # Keep unselected lanes bounded as dr.select evaluates both branches.
    near = x < 1.0
    small = x < 4.0
    r = dr.sqrt(dr.select(small, x, 1.0))
    q = 4.0 * dr.rcp(dr.select(small, 4.0, x))
    t = dr.select(small, r - dr.select(near, 0.5, 1.5), q - 0.5)

    def select(a, b, c):
        return dr.select(small, dr.select(near, a, b), c)

    # One Horner pass for all three intervals.
    re = select(low[0][0], mid[0][0], high[0][0])
    im = select(low[0][1], mid[0][1], high[0][1])
    for a, b, c in zip(low[1:], mid[1:], high[1:]):
        re = dr.fma(re, t, select(a[0], b[0], c[0]))
        im = dr.fma(im, t, select(a[1], b[1], c[1]))

    s = dr.select(near, r, 1.0)
    return mi.Complex2f(dr.select(small, s * re, dr.fma(q * q, re, 1.0)),
                        dr.select(small, s, q) * im)

def cot_times_f_utd(
        psi: mi.Float,
        x: mi.Float,
        n: mi.Float,
        kl: mi.Float) -> mi.Complex2f:
    # pylint: disable=line-too-long
    r"""
    Evaluates the UTD product :math:`\cot(\psi)\,F(x)` with a finite boundary
    limit

    Away from shadow and reflection boundaries the value coincides with
    :math:`\cot(\psi)\,F(x)`. On those boundaries
    :math:`\cot(\psi)\to\pm\infty` while :math:`F(x)\to 0` with
    :math:`x = kLa(\psi)`, and the product has the one-sided limit

    .. math::
        \lim \cot(\psi)\,F(kLa)
            = \mathrm{sign}(\sin\psi)\,n\sqrt{2\pi kL}\,e^{j\pi/4}.

    At exact coincidence (:math:`\sin\psi = 0`) the positive-sin side is used.
    The implementation uses the factored form
    :math:`\cos(\psi)\,(\sqrt{x}/\sin\psi)\,(F(x)/\sqrt{x})` so the
    cancelling factors never overflow.

    :param psi: Cotangent argument
        :math:`(\pi\pm\beta)/(2n)` [rad]
    :param x: Transition-function argument :math:`kLa\ge 0`
    :param n: Wedge parameter :math:`n = (2\pi-\text{interior})/\pi`
    :param kl: Product :math:`kL` of wavenumber and distance parameter

    :return: Complex value of :math:`\cot(\psi)\,F(x)`
    """

    sin_psi, cos_psi = dr.sincos(psi)
    abs_sin = dr.abs(sin_psi)

    # G(x) = F(x)/√x → √π e^{jπ/4} = √(π/2)(1+j) as x → 0
    x_safe = dr.maximum(x, mi.Float(0))
    sqrt_x = dr.sqrt(x_safe)
    f = f_utd(x_safe)
    g_limit = mi.Complex2f(dr.sqrt(0.5 * dr.pi), dr.sqrt(0.5 * dr.pi))
    # Below this threshold √x underflows relative to F and the quotient is
    # unstable; use the known small-argument limit instead.
    x_eps = mi.Float(1e-10)
    g = dr.select(x_safe > x_eps, f * dr.rcp(sqrt_x), g_limit)

    # √x / sin(ψ) → sign(sin ψ) · n √(2kL) at a matched UTD pole
    sgn = dr.select(sin_psi >= 0, mi.Float(1), mi.Float(-1))
    r_limit = n * dr.sqrt(dr.maximum(2 * kl, mi.Float(0))) * sgn
    # |sin ψ| and √x vanish together at boundaries; gate on both so that
    # merely small but non-singular cotangents keep the direct quotient.
    sin_eps = dr.sqrt(dr.epsilon(mi.Float))
    at_pole = (abs_sin <= sin_eps) & (x_safe <= sin_eps)
    r = dr.select(at_pole, r_limit, sqrt_x * dr.rcp(sin_psi))

    return cos_psi * r * g
