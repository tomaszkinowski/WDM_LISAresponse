r"""Support routines for the LISA response.

Everything here is pure ``jnp`` and traces cleanly. It is written as small
named steps - the source basis, the antenna-pattern factors, the angular
geometry, the detector amplitudes, the batched shift, the domain conversion -
composed by jitted entry points: ``one_arm_response_wdm``, and for the
first-order response ``zero_delay_sums`` and ``prepare_first_order_links``.
Only those carry ``@jax.jit``: the other steps are plain functions, so XLA
inlines them into the caller and fuses across the boundaries. Splitting the
work this way is therefore free, and it is what lets ``response.py`` read as a
sequence of named physical operations while the detail stays findable here.

Following the rule documented on :class:`LISAresponse`, every one of these
takes its arrays as explicit arguments rather than reading them off ``self``.
Machinery that describes no part of the response - resolving the ``link``
selector, interpolating a uniformly sampled series and budgeting memory -
lives in ``utils.utils`` instead. The orbit geometry these start from is in
``geometry``, and the time-domain reference in ``time_domain``.
"""

from fractions import Fraction
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from lisaconstants import c
from WDM.code.time_delay_filters.filters import filter_functions


#: Rows in the stencil, and the Taylor order, of ``evaluate_at_landing_times``.
#: The geometry turns by omega delta ~ 1e-4 over a delay, so order six leaves
#: below 1e-30; it is set by the tests' faster series (one cycle per 50 rows).
LANDING_NUM_TAPS = 12
LANDING_TAYLOR_ORDER = 6


def build_sky_basis(theta, phi):
    r"""
    Build the orthonormal sky-frame triad for a source direction.

    With :math:`\theta` the polar and :math:`\phi` the azimuthal angle of the
    source in the solar-system barycentric frame,

    .. math::

        \hat{u} = (\cos\theta\cos\phi,\ \cos\theta\sin\phi,\ -\sin\theta) ,

    .. math::

        \hat{v} = (\sin\phi,\ -\cos\phi,\ 0) ,

    .. math::

        \hat{n} = (\sin\theta\cos\phi,\ \sin\theta\sin\phi,\ \cos\theta) .

    :math:`\hat{n}` points from the barycentre towards the source, so the
    gravitational-wave propagation direction is
    :math:`\hat{\Omega} = -\hat{n}`. Callers form it themselves rather than
    receiving it, since it is one negation and carrying both invites sign
    confusion.

    The polarisation tensors :math:`e^+ = \hat{u}\hat{u} - \hat{v}\hat{v}` and
    :math:`e^\times = \hat{u}\hat{v} + \hat{v}\hat{u}` are deliberately not
    built. Every consumer contracts them twice with the same link vector, and
    doing that through the scalars :math:`\hat{r}\cdot\hat{u}` and
    :math:`\hat{r}\cdot\hat{v}` - see ``antenna_pattern_factors`` - is the same
    number for two dot products instead of a pair of :math:`3\times3`
    contractions per link and time sample.

    Parameters
    ----------
    theta : jnp.ndarray or float
        Polar angle of the source direction, in radians. Array shape=(...,),
        broadcast against ``phi``.
    phi : jnp.ndarray or float
        Azimuthal angle of the source direction, in radians.
        Array shape=(...,), broadcast against ``theta``.

    Returns
    -------
    u : jnp.ndarray
        Sky-frame basis vector :math:`\hat{u}`. Array shape=(..., 3).
    v : jnp.ndarray
        Sky-frame basis vector :math:`\hat{v}`. Array shape=(..., 3).
    n : jnp.ndarray
        Source direction :math:`\hat{n}`. Array shape=(..., 3).
    """
    theta, phi = jnp.broadcast_arrays(
        jnp.asarray(theta, dtype=float),
        jnp.asarray(phi, dtype=float),
    )

    cos_theta = jnp.cos(theta)
    sin_theta = jnp.sin(theta)
    cos_phi = jnp.cos(phi)
    sin_phi = jnp.sin(phi)
    zero = jnp.zeros_like(phi)

    u = jnp.stack(
        [cos_theta * cos_phi, cos_theta * sin_phi, -sin_theta], axis=-1)
    v = jnp.stack([sin_phi, -cos_phi, zero], axis=-1)
    n = jnp.stack(
        [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta], axis=-1)

    return u, v, n


def antenna_pattern_factors(link_direction, u, v):
    r"""
    Project link directions onto the polarisation basis.

    .. math::

        F^+ = (\hat{r}\cdot\hat{u})^2 - (\hat{r}\cdot\hat{v})^2 , \qquad
        F^\times = 2 (\hat{r}\cdot\hat{u})(\hat{r}\cdot\hat{v}) .

    These are the double contractions :math:`\hat{r} \cdot e^{+,\times} \cdot
    \hat{r}` written out, which is why ``build_sky_basis`` never forms the
    tensors.

    The two operands carry independent leading axes: ``u`` and ``v`` are
    indexed by source, ``link_direction`` by link and time. The output takes
    the source axes first and the link axes second, so a batch of sources
    against a set of links comes back as ``(..., num_links, num_times)``.

    Parameters
    ----------
    link_direction : jnp.ndarray
        Unit vectors :math:`\hat{r}_{sr}`.
        Array shape=(num_links, num_times, 3), or any shape ending in 3.
    u : jnp.ndarray
        Sky-frame basis vector :math:`\hat{u}`. Array shape=(..., 3).
    v : jnp.ndarray
        Sky-frame basis vector :math:`\hat{v}`. Array shape=(..., 3).

    Returns
    -------
    projection_plus : jnp.ndarray
        Plus antenna-pattern factor.
        Array shape=(...,) + link_direction.shape[:-1].
    projection_cross : jnp.ndarray
        Cross antenna-pattern factor. Same shape as ``projection_plus``.
    """
    r_dot_u = jnp.tensordot(u, link_direction, axes=([-1], [-1]))
    r_dot_v = jnp.tensordot(v, link_direction, axes=([-1], [-1]))

    return r_dot_u ** 2 - r_dot_v ** 2, 2.0 * r_dot_u * r_dot_v


def resolve_domain(wdm_class, array, from_domain : str, to_domain : str):
    r"""
    Move an array between the time and wavelet representations.

    A single place for the ``dwt``/``idwt`` decision, used on the way in by
    ``prepare_sources`` and on the way out by ``finalise_response``, so neither
    has to know which transform is needed.

    Parameters
    ----------
    wdm_class : WDM.WDM_transform
        The transform supplying ``dwt`` and ``idwt``.
    array : jnp.ndarray
        Array in the ``from_domain`` representation, shape (..., N) for
        ``"time"`` or (..., Nt, Nf) for ``"wdm"``.
    from_domain : str
        Representation ``array`` is in, ``"time"`` or ``"wdm"``.
    to_domain : str
        Representation wanted, ``"time"`` or ``"wdm"``.

    Returns
    -------
    array : jnp.ndarray
        The same data in ``to_domain``; the input unchanged when the two agree.
    """
    if from_domain == to_domain:
        return array

    return (wdm_class.dwt(array) if to_domain == "wdm"
            else wdm_class.idwt(array))


def compute_angular_geometry_wdm(theta,
                                 phi,
                                 light_travel_time,
                                 link_direction):
    r"""
    Sky-dependent quantities for the wavelet response.

    The antenna response and :math:`\tau_{sr}`, the effective light travel
    time of the link measured along the gravitational-wave propagation
    direction,

    .. math::

        \tau_{sr}(t_n) = \ell_{sr}(t_n)
            \left( 1 + \hat{n}\cdot\hat{r}_{sr}(t_n) \right) .

    This is the width of the retarded-phase window the wave is averaged over,
    :math:`\tau_{sr} = \xi_r - \xi_s`, formed here without a sender position,
    which the wavelet path does not store.

    The factor :math:`(1 + \hat{n}\cdot\hat{r}_{sr})` is the closing rate
    between photon and wavefront. It vanishes when the wave travels along the
    arm with the photon, which surfs the wavefront and accumulates no phase;
    it is :math:`\ell_{sr}` for a wave crossing the arm, and :math:`2\ell_{sr}`
    for one travelling against the photon.

    Nothing here carries a frequency axis, so these stay
    :math:`(\ldots, N_t)` and only ``compute_detector_amplitudes`` builds the
    large arrays.

    Parameters
    ----------
    theta, phi : jnp.ndarray
        Source direction angles, in radians. Array shape=(batch,). The sky
        basis is built here rather than passed in: it is angular geometry.
    light_travel_time : jnp.ndarray
        :math:`\ell_{sr}(t_n)`, in seconds. Array shape=(num_links, Nt).
    link_direction : jnp.ndarray
        :math:`\hat{r}_{sr}(t_n)`. Array shape=(num_links, Nt, 3).

    Returns
    -------
    projection_plus, projection_cross : jnp.ndarray
        Antenna-pattern factors. Array shape=(batch, num_links, Nt).
    tau : jnp.ndarray
        Effective light travel time :math:`\tau_{sr}`, in seconds. Same shape.
    source_direction : jnp.ndarray
        :math:`\hat{n}`, returned because ``compute_time_shifts`` needs it to
        form :math:`\hat{n}\cdot x_r/c`. Array shape=(batch, 3).
    """
    u, v, n = build_sky_basis(theta, phi)

    projection_plus, projection_cross = antenna_pattern_factors(
        link_direction, u, v,
    )

    direction_dot_source = jnp.tensordot(
        n, link_direction, axes=([-1], [-1]),
    )
    tau = light_travel_time * (1.0 + direction_dot_source)

    return projection_plus, projection_cross, tau, n


def compute_time_shifts(source_direction, receiver_position, tau):
    r"""
    Delay carrying each pixel to the centre of its retarded-phase window.

    .. math::

        \delta_n = \hat{n}\cdot x_r(t_n)/c - \tfrac{1}{2}\tau_{sr}(t_n)

    The wave reaching the receiver at :math:`t_n` was sampled, on average, at
    :math:`t_n + \delta_n`: the first term is the plane-wave phase at the
    receiver, the second steps back by half the effective light travel time,
    to the middle of the window.

    Parameters
    ----------
    source_direction : jnp.ndarray
        :math:`\hat{n}`, from ``compute_angular_geometry_wdm``.
        Array shape=(batch, 3).
    receiver_position : jnp.ndarray
        :math:`x_r(t_n)`, in metres. Array shape=(num_links, Nt, 3).
    tau : jnp.ndarray
        Effective light travel time, in seconds.
        Array shape=(batch, num_links, Nt).

    Returns
    -------
    time_shift : jnp.ndarray
        :math:`\delta_n`, in seconds. Array shape=(batch, num_links, Nt).
    """
    return jnp.tensordot(
        source_direction / c, receiver_position, axes=([-1], [-1]),
    ) - 0.5 * tau


def compute_roemer_delay(source_direction, constellation_centre):
    r"""
    Roemer delay of the constellation centre.

    .. math::

        \delta_R(t) = \hat{n}\cdot x_c(t)/c

    Parameters
    ----------
    source_direction : jnp.ndarray
        :math:`\hat{n}`. Array shape=(..., 3).
    constellation_centre : jnp.ndarray
        :math:`x_c(t)`, in metres. Array shape=(num_times, 3).

    Returns
    -------
    delay : jnp.ndarray
        :math:`\delta_R`, in seconds. Array shape=(..., num_times).
    """
    return jnp.tensordot(
        source_direction / c, constellation_centre, axes=([-1], [-1]),
    )


def evaluate_at_landing_times(row_values, time_shift, row_spacing):
    r"""
    Per-row detector quantities at the time each row lands after the shift.

    .. math::

        \tilde{q}_n = q\!\left( t_n - \delta_n \right)

    The shift carries row :math:`n` to :math:`t_n - \delta_n`, so a detector
    quantity multiplied in before it is sampled there to arrive at the right
    time; see ``one_arm_response_wdm``.

    A Taylor step from each row,

    .. math::

        \tilde{q}_n = \sum_{k=0}^{K} \frac{(-\delta_n / \Delta T)^k}{k!}
            \, q^{(k)}_n ,

    with the row derivatives :math:`q^{(k)}_n` those of the Lagrange
    interpolant through the ``LANDING_NUM_TAPS`` rows around :math:`n`, moved
    inward at the ends, so a landing time off the record is extrapolated. The
    stencils sit at fixed rows, so the step is static slices and no gather,
    which XLA:CPU would otherwise carry into every pixel of the amplitudes.

    Parameters
    ----------
    row_values : jnp.ndarray
        A quantity sampled at the rows :math:`t_n`. Array shape=(..., Nt).
    time_shift : jnp.ndarray
        :math:`\delta_n`, in seconds, broadcastable against ``row_values``.
    row_spacing : float
        :math:`\Delta T`, in seconds.

    Returns
    -------
    landed : jnp.ndarray
        :math:`q(t_n - \delta_n)`. Same shape as ``row_values``.
    """
    num_taps, order = LANDING_NUM_TAPS, LANDING_TAYLOR_ORDER
    num_rows = row_values.shape[-1]
    assert num_rows >= num_taps, \
                f"landing times need at least {num_taps} rows, got {num_rows=}."

    weights = landing_derivative_weights(num_taps, order)
    centre = num_taps // 2 - 1
    num_head, num_tail = centre, num_taps - centre - 1
    num_middle = num_rows - num_taps + 1
    lead = (1,) * (row_values.ndim - 1)

    # Tap j of every row and its weights, row derivatives of shape
    # (order + 1, ..., Nt): the first and last rows use the end stencils
    # off-centre, the rest the centred one. One product per tap, so no element
    # depends on the batch shape.
    derivatives = 0.0
    for j in range(num_taps):
        tap = jnp.concatenate([
            jnp.repeat(row_values[..., j:j + 1], num_head, axis=-1),
            row_values[..., j:j + num_middle],
            jnp.repeat(row_values[..., num_middle - 1 + j:num_middle + j],
                       num_tail, axis=-1),
        ], axis=-1)
        weight = jnp.concatenate([
            weights[:centre, :, j].T,
            jnp.broadcast_to(weights[centre, :, j, None],
                             (order + 1, num_middle)),
            weights[centre + 1:, :, j].T,
        ], axis=-1)
        derivatives = derivatives \
            + weight.reshape((order + 1,) + lead + (num_rows,)) * tap

    step = -jnp.broadcast_to(time_shift, row_values.shape) / row_spacing
    landed = derivatives[order]
    for k in range(order - 1, -1, -1):
        landed = derivatives[k] + step / (k + 1) * landed
    return landed


@lru_cache
def landing_derivative_weights(num_taps : int, order : int) -> np.ndarray:
    r"""
    Weights of the row derivatives of a ``num_taps``-row Lagrange stencil.

    ``weights[p, k, j]`` is the weight of tap :math:`j` in the :math:`k`-th
    derivative, in rows, of the interpolant at its own row :math:`p`, for
    :math:`k = 0, \dots,` ``order``. Array shape=(num_taps, order + 1,
    num_taps).
    """
    # In exact integers: the power basis over rows 0 .. num_taps - 1 is too
    # ill-conditioned for float64 (1e-8 off the identity at k = 0).
    weights = np.empty((num_taps, order + 1, num_taps))
    for j in range(num_taps):
        coeffs, denominator = [1], 1
        for m in range(num_taps):
            if m != j:
                coeffs = [a - m * b for a, b in zip([0] + coeffs, coeffs + [0])]
                denominator *= j - m
        for k in range(order + 1):
            for p in range(num_taps):
                value = sum(a * p**i for i, a in enumerate(coeffs))
                weights[p, k, j] = Fraction(value, denominator)
            coeffs = [i * a for i, a in enumerate(coeffs)][1:]
    return weights


def compute_detector_amplitudes(light_travel_time,
                                projection_plus,
                                projection_cross,
                                tau,
                                wavelet_freqs):
    r"""
    Per-pixel amplitudes of the one-arm transfer function.

    .. math::

        A^{+,\times}_{nm} = \tfrac{1}{2} \ell_{sr}(t_n) F^{+,\times}(t_n)
            \, \mathrm{sinc}\!\left( f_m \tau_{sr}(t_n) \right)

    The sinc is the window average of a wave at the pixel's centre frequency:
    averaging :math:`e^{2\pi i f \xi}` over a window of width
    :math:`\tau_{sr}` gives exactly :math:`\mathrm{sinc}(f \tau_{sr})`, the
    closed form the time-domain path reaches by quadrature instead.

    Evaluating it at :math:`f_m` rather than at the wave's true frequency is
    the *local-delay approximation*, the dominant error in this pipeline: L2
    of order :math:`10^{-4}`, mismatch :math:`10^{-8}`, for a source on a band
    centre, rising to :math:`5\times10^{-3}` for one halfway between two.

    This is where the frequency axis enters, so these are the first arrays of
    size :math:`(\ldots, N_t, N_f)`.

    Parameters
    ----------
    light_travel_time : jnp.ndarray
        :math:`\ell_{sr}`, in seconds. Array shape=(num_links, Nt), or
        (batch, num_links, Nt) when it has been taken to per-source times by
        ``evaluate_at_landing_times``.
    projection_plus, projection_cross : jnp.ndarray
        Antenna-pattern factors. Array shape=(batch, num_links, Nt).
    tau : jnp.ndarray
        Effective light travel time :math:`\tau_{sr}`, in seconds. Same shape.
    wavelet_freqs : jnp.ndarray
        Pixel centre frequencies :math:`f_m`, in hertz. Array shape=(Nf,).

    Returns
    -------
    amplitude_plus, amplitude_cross : jnp.ndarray
        :math:`A^{+}` and :math:`A^{\times}`.
        Array shape=(batch, num_links, Nt, Nf).
    """
    transfer = jnp.sinc(tau[..., jnp.newaxis] * wavelet_freqs)
    scale = 0.5 * light_travel_time[..., jnp.newaxis]

    return (scale * projection_plus[..., jnp.newaxis] * transfer,
            scale * projection_cross[..., jnp.newaxis] * transfer)


def build_zero_delay_weights(wdm_class, max_lag_L : int):
    r"""
    Weights of the two lag sums in ``zero_delay_sums``.

    Between atoms :math:`(n,m)` and :math:`(n',m')`, with :math:`l=n-n'` and
    :math:`\sigma=m'-m`, the sums need the overlaps

    .. math::

        P = \int\mathrm{d}t\,(t-t_{n'})\,g_{nm}(t)\,g_{n'm'}(t) , \qquad
        R = \int\mathrm{d}f\,(|f|-f_{m'})\,
            \tilde{g}_{nm}(f)\,\tilde{g}^*_{n'm'}(f) .

    In terms of the filters of ``WDM``'s ``filter_functions``, evaluated at
    :math:`x=l`, they are

    .. math::

        P = -\frac{\sigma\Delta T}{2\pi}\,Q(l)\,\mathrm{Im}\,S , \qquad
        R = \frac{\Delta F}{\pi}\,\frac{\mathrm{d}F}{\mathrm{d}x}(l)\,
            \mathrm{Im}\,S , \qquad
        S = C_{nm}C^*_{n'm'}\,e^{i\pi(m'-\sigma/2)l} ,

    with :math:`F=T` for :math:`\sigma=0` and :math:`F=T'` for
    :math:`\sigma=\pm1`. Terms in :math:`T` and :math:`T'` themselves multiply
    :math:`\mathrm{Re}\,S`, and vanish because the basis is orthonormal.

    :math:`\mathrm{Im}\,S` is a sign depending on :math:`l` and
    :math:`\sigma`, included here, times one that alternates along the output
    rows and bands, applied in ``zero_delay_sums``.

    Parameters
    ----------
    wdm_class : WDM.WDM_transform
        The transform supplying ``d``, ``A_frac``, ``dT`` and ``dF``.
    max_lag_L : int
        Maximum retained wavelet time-pixel lag, :math:`L`.

    Returns
    -------
    weights : jnp.ndarray
        Array shape=(2, 3, 2L+1), indexed by sum (:math:`P` in seconds, then
        :math:`R` in hertz), :math:`\sigma+1` and :math:`l+L`.
    """
    lags = np.arange(-max_lag_L, max_lag_L + 1)
    _, _, dTp, dT, Q, _ = np.asarray(filter_functions(
        lags.astype(float), wdm_class.d, wdm_class.A_frac))

    # cos(pi l/2) and sin(pi l/2), exactly
    cos_l = np.array([1., 0., -1., 0.])[lags % 4]
    sin_l = np.array([0., 1., 0., -1.])[lags % 4]

    weights = np.zeros((2, 3, lags.size))
    for sigma in (-1, 1):
        phase = cos_l - sigma*sin_l
        weights[0, sigma + 1] = -sigma*wdm_class.dT/(2.*np.pi) * Q*phase
        weights[1, sigma + 1] = wdm_class.dF/np.pi * dTp*phase
    weights[1, 1] = wdm_class.dF/np.pi * dT*(lags % 2)
    return jnp.asarray(weights)


@jax.jit
def zero_delay_sums(weights, wavelet_coefficients):
    r"""
    Coefficients of a waveform measured from the centre of each pixel.

    For the waveform :math:`h(t)=\sum_{nm}w_{nm}g_{nm}(t)` these are

    .. math::

        w^{t}_{n'm'} = \int\mathrm{d}t\,(t-t_{n'})\,h(t)\,g_{n'm'}(t) , \qquad
        w^{f}_{n'm'} = \int\mathrm{d}f\,(|f|-f_{m'})\,
            \tilde{h}(f)\,\tilde{g}^*_{n'm'}(f) ,

    each as a sum over the lags :math:`l` and :math:`\sigma` of
    ``build_zero_delay_weights``, reading the input at
    :math:`(n'+l,m'-\sigma)`. They multiply the time and frequency derivatives
    of the detector amplitudes, and depend on no detector quantity.

    Reads beyond the ends of the grid wrap around periodically, as in
    ``wdm_class.apply_variable_time_shift``. The overlaps are those of the
    atoms with :math:`m,m'\neq0`, so elements that touch :math:`m=0` are not
    reliable.

    Parameters
    ----------
    weights : jnp.ndarray
        From ``build_zero_delay_weights``. Array shape=(2, 3, 2L+1).
    wavelet_coefficients : jnp.ndarray
        Coefficients of one polarisation. Array shape=(Nt, Nf).

    Returns
    -------
    time_offset, freq_offset : jnp.ndarray
        :math:`w^{t}`, in seconds times the input's units, and :math:`w^{f}`,
        in hertz times them. Array shape=(Nt, Nf) each.
    """
    max_lag_L = (weights.shape[-1] - 1)//2
    num_times, num_freqs = wavelet_coefficients.shape

    # (-1)^n' and (-1)^m'
    sign_n = jnp.where(jnp.arange(num_times) % 2 == 0, 1., -1.)[:, jnp.newaxis]
    sign_m = jnp.where(jnp.arange(num_freqs) % 2 == 0, 1., -1.)[jnp.newaxis, :]

    # cyclic extension by L rows and one column, so each read is a slice
    extended = jnp.concatenate([wavelet_coefficients[-max_lag_L:],
                                wavelet_coefficients,
                                wavelet_coefficients[:max_lag_L]], axis=0)
    extended = jnp.concatenate([extended[:, -1:], extended, extended[:, :1]],
                               axis=1)

    def shifted_input(l, sigma):
        return extended[max_lag_L + l:max_lag_L + l + num_times,
                        1 - sigma:1 - sigma + num_freqs]

    # The alternating signs depend only on the parity of l and on whether
    # sigma is zero, so they are applied once to each partial sum.
    time_even, time_odd, freq_even, freq_odd, freq_same = 0., 0., 0., 0., 0.
    for l in range(max_lag_L, -max_lag_L - 1, -1):
        i = l + max_lag_L
        below, above = shifted_input(l, 1), shifted_input(l, -1)
        time_term = weights[0, 2, i]*below + weights[0, 0, i]*above
        freq_term = weights[1, 2, i]*below + weights[1, 0, i]*above
        if l % 2 == 0:
            time_even, freq_even = time_even + time_term, freq_even + freq_term
        else:
            time_odd, freq_odd = time_odd + time_term, freq_odd + freq_term
            freq_same = freq_same + weights[1, 1, i]*shifted_input(l, 0)

    return (sign_m*(sign_n*time_even + time_odd),
            sign_m*(sign_n*freq_even + freq_odd) + sign_n*freq_same)


def compute_corrected_link_grids(landed,
                                 row_spacing,
                                 wavelet_freqs,
                                 plus,
                                 cross):
    r"""
    Unshifted link coefficients, to first order in the detector amplitudes.

    An amplitude :math:`A(t,f)` that varies across a pixel is expanded about
    the pixel's centre, which gives each polarisation

    .. math::

        A_{nm}\,w_{nm} + \partial_t A_{nm}\,w^{t}_{nm}
            + \partial_f A_{nm}\,w^{f}_{nm} ,

    with :math:`w^{t}` and :math:`w^{f}` from ``zero_delay_sums`` and
    :math:`A=\tfrac12\ell_{sr}F\,\mathrm{sinc}(f\tau_{sr})` as in
    ``compute_detector_amplitudes``. The time derivative is taken along the
    rows of the landed quantities. The two polarisations are summed.

    Parameters
    ----------
    landed : tuple of jnp.ndarray
        :math:`\ell_{sr}`, :math:`F^+`, :math:`F^\times` and
        :math:`\tau_{sr}` at the landing times, each of
        shape=(batch, num_links, Nt).
    row_spacing : float
        :math:`\Delta T`, in seconds.
    wavelet_freqs : jnp.ndarray
        Pixel centre frequencies :math:`f_m`, in hertz. Array shape=(Nf,).
    plus, cross : tuple of jnp.ndarray
        :math:`w`, :math:`w^{t}` and :math:`w^{f}` of each polarisation, each
        of shape=(batch, Nt, Nf).

    Returns
    -------
    unshifted : jnp.ndarray
        Array shape=(batch, num_links, Nt, Nf).
    """
    light_travel_time, projection_plus, projection_cross, tau = landed
    scale_plus = 0.5 * light_travel_time * projection_plus
    scale_cross = 0.5 * light_travel_time * projection_cross

    def per_pixel(rows):
        return rows[..., jnp.newaxis]

    def rate(rows):
        return per_pixel(jnp.gradient(rows, row_spacing, axis=-1))

    def polarisation_sum(row_plus, row_cross, k):
        return (row_plus * plus[k][:, jnp.newaxis]
                + row_cross * cross[k][:, jnp.newaxis])

    # sinc(x) and its derivative (cos(pi x) - sinc(x))/x, which is 0 at x = 0
    x = per_pixel(tau) * wavelet_freqs
    transfer = jnp.sinc(x)
    slope = jnp.where(x == 0., 0., (jnp.cos(jnp.pi*x) - transfer)
                      / jnp.where(x == 0., 1., x))

    row_plus, row_cross = per_pixel(scale_plus), per_pixel(scale_cross)
    constant = (polarisation_sum(row_plus, row_cross, 0)
                + polarisation_sum(rate(scale_plus), rate(scale_cross), 1))
    sloped = (wavelet_freqs * rate(tau) * polarisation_sum(row_plus, row_cross, 1)
              + per_pixel(tau) * polarisation_sum(row_plus, row_cross, 2))

    return transfer * constant + slope * sloped


def apply_batch_shift(wdm_class,
                      filter_tables,
                      wavelet_coefficients,
                      time_shift,
                      delay_rate = None):
    r"""
    Apply a per-link variable time shift to a batch of coefficient grids.

    With ``delay_rate`` given the shift is
    ``wdm_class.apply_variable_time_shift_first``, which follows the delay to
    first order across each row; without it,
    ``wdm_class.apply_variable_time_shift``, which holds it constant. Both take
    one :math:`(N_t, N_f)` grid and one :math:`(N_t,)` delay, so the source and link axes are flattened
    together and the grids are swept one at a time.

    The sweep is a python loop, which unrolls into the graph. That is worth
    2.7x over the ``lax.scan`` this used to be, for a bit-identical result:
    the shift is a chain of :math:`2L+1` accumulations over
    :math:`(N_t, N_f)` arrays, and XLA:CPU fuses that chain into one pass only
    when it is not inside a loop body. Vmapping instead is worse still,
    measured 18.5% slower than the scan.

    The graph therefore grows with the number of grids, so a large source
    batch is better looped over on the host than passed in as a leading axis.

    The delay is passed with its own sign, not negated. Shifting the
    *coefficients* is the active transformation and carries the opposite sign
    to shifting the basis functions, since
    :math:`\langle f(t-\delta), g_{nm}(t)\rangle = \langle f(t),
    g_{nm}(t+\delta)\rangle`, so passing :math:`\delta_n` samples the wave at
    :math:`t + \delta_n` - the window centre.

    How accurate the zeroth-order shift is depends on whether the delay varies. A constant
    delay is shifted essentially exactly: at :math:`L=25` a shifted tone
    matches the transform of the exactly shifted signal to a mismatch of
    :math:`10^{-11}` on a band centre and :math:`6\times10^{-8}` halfway
    between two. A varying delay is sampled once per row, and every lag
    feeding row :math:`n` sees :math:`\delta_n`. On a band centre that costs
    nothing measurable, :math:`2\times10^{-10}`, but a tone whose power is
    split between two bands pays for it. Halfway between band centres, the
    one-year orbital delay - :math:`\pm 436` s, changing by up to 0.086 s per
    row at :math:`\Delta T = 1000` s - leaves mismatches of
    :math:`8\times10^{-7}`, :math:`10^{-5}` and :math:`4\times10^{-5}` at 1, 5
    and 10 mHz. At 5 and 10 mHz it grows as the square of the delay's rate of
    change. This is the off-bin error of the full response, not the
    band-centre frequency in the sinc, and at 10 mHz it is already within a
    factor of two of the SNR-100 threshold of :math:`5\times10^{-5}`: higher
    frequencies, higher SNR or a coarser :math:`\Delta T` can be expected to
    cross it.

    Passing ``delay_rate`` removes the part linear in the delay's rate.

    The shift wraps periodically at the ends of the record rather than running
    off it. Pixel row :math:`n` reads rows :math:`n-L \ldots n+L`, the kernel
    having hard support at :math:`\pm L` and nothing beyond, so on an unpadded
    record exactly :math:`L` rows at each end are contaminated.

    Zero padding the input remains the caller's responsibility, and
    :math:`\lceil L/2 \rceil` rows *at each end* suffices - not :math:`L`.
    Padding both ends is what halves it: the first physical row reads down to
    :math:`P-L`, which wraps to :math:`N_t+P-L`, and that lands inside the
    *trailing* pad whenever :math:`2P \geq L`, so the wrapped read returns
    zeros rather than signal. In samples that is
    :math:`\lceil L/2 \rceil N_f` per side.

    ``utils.wdm_padding_info`` also rounds the leading pad up to an even number
    of rows. That is bookkeeping, not correctness - it keeps differently padded
    grids comparable - and affects no response calculation.

    Parameters
    ----------
    wdm_class : WDM.WDM_transform
        The transform supplying ``apply_variable_time_shift``.
    filter_tables : jnp.ndarray
        Time-delay filter tables, shape=(6, 2L+1, num_interp_points).
    wavelet_coefficients : jnp.ndarray
        Unshifted coefficients. Array shape=(batch, num_links, Nt, Nf).
    time_shift : jnp.ndarray
        Delay per pixel row, in seconds. Array shape=(batch, num_links, Nt).
    delay_rate : jnp.ndarray
        Time derivative of ``time_shift`` at each row, dimensionless. Same
        shape. Optional.

    Returns
    -------
    shifted : jnp.ndarray
        Array shape=(batch, num_links, Nt, Nf).
    """
    batch_size, num_links, num_times, num_freqs = wavelet_coefficients.shape
    num_grids = batch_size * num_links

    coefficients = wavelet_coefficients.reshape(
        num_grids, num_times, num_freqs)
    delta = time_shift.reshape(num_grids, num_times)

    if delay_rate is None:
        shifted = jnp.stack([
            wdm_class.apply_variable_time_shift(
                filter_tables, coefficients[grid], delta[grid],
            )
            for grid in range(num_grids)
        ])
    else:
        delta_dot = delay_rate.reshape(num_grids, num_times)
        shifted = jnp.stack([
            wdm_class.apply_variable_time_shift_first(
                filter_tables, coefficients[grid], delta[grid], delta_dot[grid],
            )
            for grid in range(num_grids)
        ])

    return shifted.reshape(batch_size, num_links, num_times, num_freqs)


def compute_landed_quantities(theta,
                              phi,
                              light_travel_time,
                              link_direction,
                              receiver_position,
                              row_spacing,
                              constellation_centre = None):
    r"""
    The delay of each link, and its detector quantities at the landing times.

    For a waveform given at the solar-system barycentre these are
    :math:`\delta_n` and the quantities at :math:`t_n-\delta_n`.

    A LISA-centric waveform, :math:`h_R(t)=h(t+\delta_R(t))` with
    :math:`\delta_R=\hat{n}\cdot x_c/c` the Roemer delay of the constellation
    centre, already carries most of that delay. What is left to apply is

    .. math::

        \delta^{\rm res}_n = \frac{\delta_n-\delta_R(t_n)}
                                  {1+\dot{\delta}_R(t_n)} ,

    which replaces :math:`\delta_n` throughout. The frequencies of
    :math:`h_R` are those of :math:`h` times :math:`1+\dot{\delta}_R`, so the
    width entering :math:`\mathrm{sinc}(f\tau)` becomes
    :math:`\tau_{sr}/(1+\dot{\delta}_R)`.

    Parameters
    ----------
    theta, phi : jnp.ndarray
        Source direction angles, in radians. Array shape=(batch,).
    light_travel_time : jnp.ndarray
        :math:`\ell_{sr}(t_n)`, in seconds. Array shape=(num_links, Nt).
    link_direction : jnp.ndarray
        :math:`\hat{r}_{sr}(t_n)`. Array shape=(num_links, Nt, 3).
    receiver_position : jnp.ndarray
        :math:`x_r(t_n)`, in metres. Array shape=(num_links, Nt, 3).
    row_spacing : float
        :math:`\Delta T`, in seconds.
    constellation_centre : None or jnp.ndarray
        :math:`x_c(t_n)`, in metres, shape=(Nt, 3), when the waveform is
        LISA-centric; ``None`` when it is given at the barycentre. Optional.

    Returns
    -------
    time_shift : jnp.ndarray
        The delay left to apply, in seconds.
        Array shape=(batch, num_links, Nt).
    landed : jnp.ndarray
        :math:`\ell_{sr}`, :math:`F^+`, :math:`F^\times` and
        :math:`\tau_{sr}`, the last rescaled as above, at the landing times.
        Array shape=(4, batch, num_links, Nt).
    """
    projection_plus, projection_cross, tau, source_direction = (
        compute_angular_geometry_wdm(
            theta, phi, light_travel_time, link_direction,
        )
    )

    time_shift = compute_time_shifts(source_direction, receiver_position, tau)

    if constellation_centre is not None:
        roemer = compute_roemer_delay(source_direction, constellation_centre)
        stretch = 1.0 + jnp.gradient(roemer, row_spacing, axis=-1)
        time_shift = ((time_shift - roemer[:, jnp.newaxis])
                      / stretch[:, jnp.newaxis])
        tau = tau / stretch[:, jnp.newaxis]

    landed = evaluate_at_landing_times(
        jnp.stack(jnp.broadcast_arrays(
            light_travel_time, projection_plus, projection_cross, tau,
        )),
        time_shift, row_spacing,
    )
    return time_shift, landed


@partial(jax.jit, static_argnames=("wdm_class",))
def one_arm_response_wdm(wdm_class,
                         filter_tables,
                         wavelet_plus,
                         wavelet_cross,
                         theta,
                         phi,
                         light_travel_time,
                         link_direction,
                         receiver_position,
                         wavelet_freqs,
                         constellation_centre = None):
    r"""
    Zeroth-order one-arm response in the wavelet domain, for every link and
    source.

    The delay is held constant across each row, and the detector amplitudes
    across each pixel; ``one_arm_response_wdm_first`` follows both to first
    order. Where ``time_domain.one_arm_time_domain_chunk`` evaluates
    the retarded-phase integral node by node, this evaluates it once per pixel
    in closed form and then moves the result to the retarded phase with the
    WDM time-shift operator, which is what makes it fast enough for a
    likelihood.

    The closed form is exact for a monochromatic wave. Averaging
    :math:`e^{2\pi i f \xi}` over the window of width :math:`2\tau_n` gives
    :math:`\mathrm{sinc}(2 f \tau_n)`, so the pixel amplitude is

    .. math::

        A^{+,\times}_{nm} = \tfrac{1}{2} \ell_{sr}(t'_n) F^{+,\times}(t'_n)
            \, \mathrm{sinc}\!\left( 2 f_m \tau(t'_n) \right) ,
        \qquad t'_n = t_n - \delta_n ,

    and the unshifted coefficients are
    :math:`w^\xi = A^+ w^{h_+} + A^\times w^{h_\times}`. Evaluating the sinc at
    the pixel's own centre frequency :math:`f_m` is the *local-delay
    approximation*, and it is the dominant error in this pipeline at an L2 of
    order :math:`10^{-4}` - far above the light-travel-time solve, the filter
    tables, or anything the time-domain path contributes. That is why the
    time-domain path exists to check it.

    The shift then samples the wave at :math:`t_n + \delta_n` through
    ``wdm_class.apply_variable_time_shift``, which applies a time-varying delay
    directly in the wavelet domain rather than returning to the time series.
    The shift moves the amplitudes with the coefficients they multiply, so they
    are taken at :math:`t'_n`, where each row lands: the response is
    :math:`A(t)\,h(t + \delta(t))`, with only the waveform retarded. The delay
    stays at :math:`t_n`, the output row it is applied for.

    Links are swept one at a time in ``apply_batch_shift``, which is where the
    runtime of this path very nearly all sits - 98% of it at a year.

    Parameters
    ----------
    wdm_class : WDM.WDM_transform
        The transform supplying ``apply_variable_time_shift``. Static under
        ``jit``.
    filter_tables : jnp.ndarray
        Time-delay filter tables, shape=(6, 2L+1, num_interp_points).
    wavelet_plus : jnp.ndarray
        Wavelet coefficients of :math:`h_+`. Array shape=(batch, Nt, Nf).
    wavelet_cross : jnp.ndarray
        Wavelet coefficients of :math:`h_\times`. Array shape=(batch, Nt, Nf).
    theta, phi : jnp.ndarray
        Source direction angles, in radians. Array shape=(batch,).
    light_travel_time : jnp.ndarray
        :math:`\ell_{sr}(t_n)`, in seconds. Array shape=(num_links, Nt).
    link_direction : jnp.ndarray
        :math:`\hat{r}_{sr}(t_n)`. Array shape=(num_links, Nt, 3).
    receiver_position : jnp.ndarray
        :math:`x_r(t_n)`, in metres. Array shape=(num_links, Nt, 3).
    wavelet_freqs : jnp.ndarray
        Pixel centre frequencies :math:`f_m`, in hertz. Array shape=(Nf,).
    constellation_centre : None or jnp.ndarray
        Given when the waveform is LISA-centric; see
        ``compute_landed_quantities``. Optional.

    Returns
    -------
    response : jnp.ndarray
        Link delay fluctuations :math:`\delta \ell_{sr}`, in seconds, as
        wavelet coefficients. Array shape=(batch, num_links, Nt, Nf).
    """
    time_shift, landed = compute_landed_quantities(
        theta, phi, light_travel_time, link_direction, receiver_position,
        wdm_class.dT, constellation_centre,
    )

    amplitude_plus, amplitude_cross = compute_detector_amplitudes(
        *landed, wavelet_freqs,
    )

    unshifted = (amplitude_plus * wavelet_plus[:, jnp.newaxis]
                 + amplitude_cross * wavelet_cross[:, jnp.newaxis])

    return apply_batch_shift(
        wdm_class, filter_tables, unshifted, time_shift,
    )


def one_arm_response_wdm_first(wdm_class,
                               filter_tables,
                               zero_delay_weights,
                               wavelet_plus,
                               wavelet_cross,
                               theta,
                               phi,
                               light_travel_time,
                               link_direction,
                               receiver_position,
                               wavelet_freqs,
                               constellation_centre = None):
    r"""
    First-order one-arm response in the wavelet domain, for every link and
    source.

    The response of ``one_arm_response_wdm`` with the three quantities it holds
    constant followed to first order:

    - the detector amplitudes in time across a row, and in frequency across a
      band, in ``compute_corrected_link_grids``;
    - the delay across a row, in ``wdm_class.apply_variable_time_shift_first``.

    The lag sums behind the amplitude corrections do not depend on the link,
    so they are taken once per polarisation.

    The sums, the link grids and each shift are separate jitted calls, and this
    function is not jitted itself. In one graph XLA:CPU evaluates the earlier
    stages again inside the later ones, which at :math:`N_t=2048`,
    :math:`N_f=1024` and six links makes the call a third slower and its
    compilation several times longer. Wrapping it in ``jax.jit`` brings that
    back.

    Parameters
    ----------
    zero_delay_weights : jnp.ndarray
        From ``build_zero_delay_weights``. The other parameters are those of
        ``one_arm_response_wdm``.

    Returns
    -------
    response : jnp.ndarray
        Link delay fluctuations :math:`\delta \ell_{sr}`, in seconds, as
        wavelet coefficients. Array shape=(batch, num_links, Nt, Nf).
    """
    def with_offsets(coefficients):
        sums = [zero_delay_sums(zero_delay_weights, grid)
                for grid in coefficients]
        time_offset, freq_offset = zip(*sums)
        return coefficients, jnp.stack(time_offset), jnp.stack(freq_offset)

    unshifted, time_shift, delay_rate = prepare_first_order_links(
        with_offsets(wavelet_plus), with_offsets(wavelet_cross),
        theta, phi, light_travel_time, link_direction, receiver_position,
        wavelet_freqs, wdm_class.dT, constellation_centre,
    )

    return apply_batch_shift(
        wdm_class, filter_tables, unshifted, time_shift, delay_rate=delay_rate,
    )


@jax.jit
def prepare_first_order_links(plus,
                              cross,
                              theta,
                              phi,
                              light_travel_time,
                              link_direction,
                              receiver_position,
                              wavelet_freqs,
                              row_spacing,
                              constellation_centre = None):
    r"""
    Everything the first-order shift of each link needs.

    Parameters
    ----------
    plus, cross : tuple of jnp.ndarray
        Coefficients of each polarisation and their two offsets, as in
        ``compute_corrected_link_grids``. The other parameters are those of
        ``compute_landed_quantities``, and ``wavelet_freqs`` the pixel centre
        frequencies, in hertz.

    Returns
    -------
    unshifted : jnp.ndarray
        From ``compute_corrected_link_grids``.
        Array shape=(batch, num_links, Nt, Nf).
    time_shift : jnp.ndarray
        :math:`\delta_n`, in seconds. Array shape=(batch, num_links, Nt).
    delay_rate : jnp.ndarray
        :math:`\dot{\delta}_n`, dimensionless. Same shape.
    """
    time_shift, landed = compute_landed_quantities(
        theta, phi, light_travel_time, link_direction, receiver_position,
        row_spacing, constellation_centre,
    )

    unshifted = compute_corrected_link_grids(
        landed, row_spacing, wavelet_freqs, plus, cross,
    )

    return (unshifted, time_shift,
            jnp.gradient(time_shift, row_spacing, axis=-1))


def broadcast_sources(wdm_class,
                      theta,
                      phi,
                      h_plus,
                      h_cross,
                      in_domain : str,
                      target_domain : str):
    r"""
    Validate a batch of sources, put it in one domain and give it one axis.

    Plumbing shared by both response methods, which differ only in the domain
    their kernel wants the waveform in. The leading axes of ``theta``, ``phi``
    and the two waveforms are broadcast against each other and then flattened
    to a single batch axis, so the jitted kernels see a fixed rank whatever the
    caller passed. ``batch_shape`` comes back so ``finalise_response`` can
    restore the caller's axes at the end.

    The sky basis is deliberately *not* built here: it is a physical quantity
    with its own name, so the caller does ``build_sky_basis(theta, phi)`` on
    the broadcast angles returned below, and it stays visible alongside the
    other named steps.

    Parameters
    ----------
    wdm_class : WDM.WDM_transform
        The transform supplying ``dwt``/``idwt`` and the grid sizes.
    theta, phi : jnp.ndarray or float
        Source direction angles, in radians. Array shape=(...,).
    h_plus, h_cross : jnp.ndarray
        Polarisations in the ``in_domain`` representation.
    in_domain : str
        Domain the waveforms arrive in, ``"time"`` or ``"wdm"``.
    target_domain : str
        Domain the kernel needs, ``"time"`` or ``"wdm"``.

    Returns
    -------
    h_plus, h_cross : jnp.ndarray
        Waveforms in ``target_domain``, with one leading batch axis.
    theta, phi : jnp.ndarray
        Angles broadcast to the batch and flattened. Array shape=(batch,).
    batch_shape : tuple
        The broadcast leading shape, for restoring the output's axes.
    """
    assert in_domain in ("time", "wdm"), \
                f"in_domain must be 'time' or 'wdm', got {in_domain!r}."

    h_plus = jnp.asarray(h_plus)
    h_cross = jnp.asarray(h_cross)

    given = ((wdm_class.Nt, wdm_class.Nf) if in_domain == "wdm"
             else (wdm_class.N,))
    for name, array in (("h_plus", h_plus), ("h_cross", h_cross)):
        assert array.shape[-len(given):] == given, \
                    f"With {in_domain=}, {name} must end in axes " \
                    f"{given}, got {array.shape=}."

    h_plus = resolve_domain(wdm_class, h_plus, in_domain, target_domain)
    h_cross = resolve_domain(wdm_class, h_cross, in_domain, target_domain)

    wanted = ((wdm_class.Nt, wdm_class.Nf) if target_domain == "wdm"
              else (wdm_class.N,))

    theta = jnp.asarray(theta, dtype=float)
    phi = jnp.asarray(phi, dtype=float)

    batch_shape = jnp.broadcast_shapes(
        theta.shape,
        phi.shape,
        h_plus.shape[:-len(wanted)],
        h_cross.shape[:-len(wanted)],
    )
    batch_size = int(np.prod(batch_shape, dtype=int))

    return (
        jnp.broadcast_to(
            h_plus, batch_shape + wanted).reshape((batch_size,) + wanted),
        jnp.broadcast_to(
            h_cross, batch_shape + wanted).reshape((batch_size,) + wanted),
        jnp.broadcast_to(theta, batch_shape).reshape(batch_size),
        jnp.broadcast_to(phi, batch_shape).reshape(batch_size),
        batch_shape,
    )


def finalise_response(wdm_class,
                      response,
                      from_domain : str,
                      out_domain : str,
                      batch_shape : tuple,
                      num_links : int,
                      drop_link_axis : bool):
    r"""
    Convert a response to the requested domain and restore its axes.

    The two response methods differ in the domain their kernel produces but
    agree on everything after it, so the conversion, the unflattening of the
    batch axis and the link-axis squeeze are done once here.

    A ``"time"`` to ``"wdm"`` conversion is driven one link at a time. The
    transform builds a complex intermediate the size of its input, so
    transforming every link together would multiply the peak allocation by the
    number of links for no gain; the reverse direction has no such intermediate
    and goes in one call.

    Parameters
    ----------
    wdm_class : WDM.WDM_transform
        The transform supplying ``dwt``/``idwt``.
    response : jnp.ndarray
        Response with a single leading batch axis, shape=(batch, num_links, N)
        or (batch, num_links, Nt, Nf).
    from_domain : str
        Domain the kernel produced, ``"time"`` or ``"wdm"``.
    out_domain : str
        Domain requested by the caller, ``"time"`` or ``"wdm"``.
    batch_shape : tuple
        Leading shape to restore, from ``prepare_sources``.
    num_links : int
        Number of links on axis 1.
    drop_link_axis : bool
        Whether the caller asked for a single link by a scalar specifier.

    Returns
    -------
    response : jnp.ndarray
        Array shape=batch_shape + (num_links, N), or
        batch_shape + (num_links, Nt, Nf), with the link axis dropped when
        ``drop_link_axis``.
    """
    if from_domain != out_domain:
        # One link at a time when transforming forward: the transform builds a
        # complex intermediate the size of its input, so doing every link at
        # once would multiply the peak by the link count for no gain. The
        # inverse has no such intermediate and goes in one call.
        if out_domain == "wdm":
            response = jnp.stack(
                [resolve_domain(wdm_class, response[:, index],
                                from_domain, out_domain)
                 for index in range(num_links)],
                axis=1,
            )
        else:
            response = resolve_domain(
                wdm_class, response, from_domain, out_domain)

    tail = ((wdm_class.Nt, wdm_class.Nf) if out_domain == "wdm"
            else (wdm_class.N,))
    response = response.reshape(batch_shape + (num_links,) + tail)

    # The link axis sits just after the batch axes in either domain.
    if drop_link_axis:
        response = jnp.squeeze(response, axis=len(batch_shape))

    return response
