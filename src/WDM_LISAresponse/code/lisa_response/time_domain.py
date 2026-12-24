r"""The time-domain reference for the LISA response.

Evaluates the retarded-phase integral of each link directly, node by node, on
the full sample grid. It is the definition the wavelet response of
``response_sub`` is checked against, and shares that module's sky basis and
antenna patterns, and the link geometry of ``geometry``.

``one_arm_time_domain_chunk`` is the jitted kernel for one block of reception
times, and ``one_arm_time_domain_blocked`` drives it over the record from the
host, where the orbits have to be evaluated.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from lisaconstants import c

from ..utils.utils import interpolate_uniform_grid
from .geometry import build_link_geometry
from .response_sub import antenna_pattern_factors, build_sky_basis


def compute_angular_geometry_td(theta,
                                phi,
                                light_travel_time,
                                link_direction,
                                receiver_position,
                                sender_position,
                                reception_times):
    r"""
    Sky-dependent quantities for the time-domain response.

    Everything the quadrature needs from the source direction: the antenna
    response, the two ends of the retarded-phase window, and the projection of
    the propagation direction on the link.

    The window runs between the retarded wave phase at emission and at
    reception,

    .. math::

        \xi_r = t - \hat{\Omega}\cdot x_r(t)/c , \qquad
        \xi_s = t - \ell_{sr}(t)
                  - \hat{\Omega}\cdot x_s(t-\ell_{sr})/c ,

    both formed from the positions the geometry solve produced. A test comparing the two routes must scale its tolerance with
    :math:`t_0` rather than fix it.

    Parameters
    ----------
    theta, phi : jnp.ndarray
        Source direction angles, in radians. Array shape=(batch,). The sky
        basis is built here rather than passed in: it is angular geometry, and
        nothing outside this function needs it.
    light_travel_time : jnp.ndarray
        :math:`\ell_{sr}`, in seconds. Array shape=(num_links, chunk).
    link_direction : jnp.ndarray
        :math:`\hat{r}_{sr}`. Array shape=(num_links, chunk, 3).
    receiver_position : jnp.ndarray
        :math:`x_r`, in metres. Array shape=(num_links, chunk, 3).
    sender_position : jnp.ndarray
        :math:`x_s` at emission, in metres. Array shape=(num_links, chunk, 3).
    reception_times : jnp.ndarray
        Reception times, as offsets from waveform sample zero, in seconds.
        Array shape=(chunk,).

    Returns
    -------
    projection_plus, projection_cross : jnp.ndarray
        Antenna-pattern factors. Array shape=(batch, num_links, chunk).
    xi_receive : jnp.ndarray
        Retarded phase at reception, :math:`\xi_r`, in seconds. Same shape.
    tau : jnp.ndarray
        Effective light travel time :math:`\tau_{sr} = \xi_r - \xi_s`, in
        seconds. Same shape.
    omega_dot_direction : jnp.ndarray
        :math:`\hat{\Omega}\cdot\hat{r}_{sr}`, which sets the response
        prefactor. Same shape.
    """
    u, v, n = build_sky_basis(theta, phi)
    propagation_direction = -n

    projection_plus, projection_cross = antenna_pattern_factors(
        link_direction, u, v,
    )

    # (batch, num_links, chunk) from (batch, 3) against (num_links, chunk, 3).
    omega_dot_direction = jnp.tensordot(
        propagation_direction, link_direction, axes=([-1], [-1]),
    )
    omega_dot_receiver = jnp.tensordot(
        propagation_direction, receiver_position / c, axes=([-1], [-1]),
    )
    omega_dot_sender = jnp.tensordot(
        propagation_direction, sender_position / c, axes=([-1], [-1]),
    )

    xi_receive = reception_times - omega_dot_receiver

    # tau = xi_receive - xi_emit, with the reception time cancelled
    # analytically rather than in floating point.
    tau = light_travel_time + omega_dot_sender - omega_dot_receiver

    return (projection_plus, projection_cross, xi_receive,
            tau, omega_dot_direction)


@partial(jax.jit, static_argnames=("num_integral_points", "num_taps"))
def one_arm_time_domain_chunk(h_plus,
                              h_cross,
                              theta,
                              phi,
                              light_travel_time,
                              link_direction,
                              receiver_position,
                              sender_position,
                              chunk_times,
                              waveform_step : float,
                              num_integral_points : int = 12,
                              num_taps : int = 12):
    r"""
    One-arm time-domain response for one block of reception times.

    This is the time-domain formulation, evaluated directly rather than through
    the WDM filter tables. The fractional frequency shift accumulated along a
    directed link is the wave averaged over the null geodesic that connects
    emission to reception, so the link delay fluctuation is

    .. math::

        \delta \ell_{sr}(t) =
            \frac{1}{2\left(1 - \hat{\Omega}\cdot\hat{r}_{sr}\right)}
            \int_{\xi_s}^{\xi_r}
                \left[ F^+ h_+(\xi) + F^\times h_\times(\xi) \right]
            \mathrm{d}\xi ,

    with the retarded wave phase evaluated at the two endpoints,

    .. math::

        \xi_r = t - \hat{\Omega}\cdot x_r(t)/c , \qquad
        \xi_s = t - \ell_{sr}(t) - \hat{\Omega}\cdot x_s(t-\ell_{sr})/c .

    Both endpoints come from their definitions, using the sender and receiver
    positions the geometry solve produced. The wavelet path stores receiver
    positions only, and reaches the same window width through
    :math:`\tau_{sr} = \ell_{sr}(1 + \hat{n}\cdot\hat{r}_{sr})`.

    The prefactor stays an explicit ratio rather than folding into
    :math:`\ell_{sr}/2` by the same identity. It is regular as written, the
    window closing at the same rate as the denominator; only an exact float
    equality :math:`\hat{\Omega}\cdot\hat{r}_{sr} = 1` gives :math:`0/0`,
    and that direction is genuinely singular in this model.

    Two independent errors enter and neither knob repairs the other: the
    quadrature, set by the node count :math:`P`, and the interpolation, which
    falls as :math:`(2\pi f \delta t)^{n-1}` with the stencil width :math:`n`.
    The quadrature is Gauss-Legendre, so on this smooth integrand its error
    falls exponentially in :math:`P` once :math:`P` exceeds about half the
    phase :math:`2\pi f W` swept across the window :math:`W`. That phase is
    at most about 10 radians (0.1 Hz on a link with
    :math:`1 - \hat{\Omega}\cdot\hat{r}_{sr} = 2`), and twelve nodes leave
    the quadrature at :math:`10^{-13}` there and at rounding level below,
    where a trapezoidal rule needs thousands of nodes to reach
    :math:`10^{-6}`. The
    interpolation matters more than it looks, because the window is *narrower
    than the sample spacing* - 1.63 intervals at LISA's 8.3 s arm and 5 s
    cadence - so every node is a sub-sample reconstruction rather than a
    lookup. With the quadrature converged it is the term left, so
    ``num_taps`` is the one worth tuning; see ``interpolate_uniform_grid``.
    The wavelet path meets the same difficulty and answers it through its
    filter tables instead.

    The mean is a Gauss-Legendre rule on ``num_integral_points`` nodes across
    the window, accumulated in a ``jax.lax.fori_loop`` rather than
    materialised, so peak memory is one ``(batch, links, chunk)`` array per
    node and *not* ``num_integral_points`` times that. The node count
    therefore costs time and not memory.

    Parameters
    ----------
    h_plus : jnp.ndarray
        Plus polarisation sampled on the waveform grid.
        Array shape=(batch, num_samples).
    h_cross : jnp.ndarray
        Cross polarisation sampled on the waveform grid.
        Array shape=(batch, num_samples).
    theta, phi : jnp.ndarray
        Source direction angles, in radians. Array shape=(batch,).
    light_travel_time : jnp.ndarray
        Light-travel time :math:`\ell_{sr}`, in seconds, on this block of
        reception times. Array shape=(num_links, chunk).
    link_direction : jnp.ndarray
        Unit vectors :math:`\hat{r}_{sr}` on this block.
        Array shape=(num_links, chunk, 3).
    receiver_position : jnp.ndarray
        Receiver positions :math:`x_r`, in metres, on this block.
        Array shape=(num_links, chunk, 3).
    sender_position : jnp.ndarray
        Sender positions :math:`x_s` at emission time, in metres, on this
        block. Array shape=(num_links, chunk, 3).
    chunk_times : jnp.ndarray
        Reception times of this block, as offsets from waveform sample zero,
        in seconds. Array shape=(chunk,).
    waveform_step : float
        Waveform sample spacing, in seconds.
    num_integral_points : int
        Number of Gauss-Legendre nodes per link integral, at least one.
        Static under ``jit``. Optional.
    num_taps : int
        Stencil width for the waveform interpolation, even and at least two.
        Static under ``jit``. Optional.
    Returns
    -------
    response : jnp.ndarray
        Link delay fluctuation :math:`\delta \ell_{sr}`, in seconds.
        Array shape=(batch, num_links, chunk).
    """
    projection_plus, projection_cross, xi_receive, tau, \
        omega_dot_direction = compute_angular_geometry_td(
            theta, phi, light_travel_time, link_direction, receiver_position,
            sender_position, chunk_times,
        )

    batch_size, num_links, chunk_size = tau.shape
    flat_shape = (batch_size, num_links * chunk_size)

    # Gauss-Legendre on [-1, 1], mapped to fractions of the window on [0, 1]
    # with weights summing to one. Tabulated at trace time: the node count is
    # static, so these are compile-time constants.
    unit_nodes, unit_weights = np.polynomial.legendre.leggauss(
        num_integral_points)
    node_fractions = jnp.asarray(0.5 * (unit_nodes + 1.0))
    node_weights = jnp.asarray(0.5 * unit_weights)

    def accumulate(node, carry):
        r"""Add one Gauss-Legendre node to the running plus/cross means."""
        total_plus, total_cross = carry

        # xi runs from the emission endpoint up to the reception endpoint.
        offset = tau * (1.0 - node_fractions[node])
        query = (xi_receive - offset).reshape(flat_shape)

        weight = node_weights[node]

        # The waveform grid starts at zero because the caller hands this
        # kernel offsets from sample zero, never absolute times.
        sampled_plus = interpolate_uniform_grid(
            h_plus, 0.0, waveform_step, query, num_taps,
        )
        sampled_cross = interpolate_uniform_grid(
            h_cross, 0.0, waveform_step, query, num_taps,
        )

        return (
            total_plus + weight * sampled_plus.reshape(tau.shape),
            total_cross + weight * sampled_cross.reshape(tau.shape),
        )

    mean_plus, mean_cross = jax.lax.fori_loop(
        0,
        num_integral_points,
        accumulate,
        (jnp.zeros_like(tau), jnp.zeros_like(tau)),
    )

    return 0.5 * tau / (1.0 - omega_dot_direction) * (
        projection_plus * mean_plus + projection_cross * mean_cross
    )


def one_arm_time_domain_blocked(orbits,
                                links,
                                t0 : float,
                                dt : float,
                                num_samples : int,
                                chunk_size : int,
                                h_plus,
                                h_cross,
                                theta,
                                phi,
                                num_integral_points : int = 12,
                                num_taps : int = 12):
    r"""
    Drive ``one_arm_time_domain_chunk`` over the reception grid in blocks.

    The kernel is jitted and the geometry solve is not, so the two meet here:
    each block has its geometry built on the host and is then handed to the
    device in one call. Blocking is what makes the path runnable at all - see
    ``utils.resolve_time_chunk_size`` for the arithmetic - and the result does
    not depend on the block length.

    Blocks are padded to a fixed length by repeating the last reception time,
    so the kernel sees one shape and compiles once. The padded tail is
    discarded on the way out.

    Parameters
    ----------
    orbits : lisaorbits.Orbits
        Orbit provider exposing ``compute_position(t, sc=[...])``.
    links : tuple
        Directed links as ``(sender, receiver)`` pairs, in output order.
    t0 : float
        Time of sample zero, in seconds.
    dt : float
        Sample cadence, in seconds.
    num_samples : int
        Length of the reception grid, :math:`N`.
    chunk_size : int
        Block length in samples.
    h_plus, h_cross : jnp.ndarray
        Polarisations on the sample grid. Array shape=(batch, N).
    theta, phi : jnp.ndarray
        Source direction angles, in radians. Array shape=(batch,).
    num_integral_points : int
        Gauss-Legendre nodes per link integral. Optional.
    num_taps : int
        Waveform interpolation stencil width. Optional.

    Returns
    -------
    response : jnp.ndarray
        Link delay fluctuations, in seconds. Array shape=(batch, num_links, N).
    """
    blocks = []

    for start in range(0, num_samples, chunk_size):
        stop = min(start + chunk_size, num_samples)

        # The orbits need absolute time; the kernel works in offsets from the
        # waveform's first sample, so its grid starts at zero.
        sample_offsets = np.arange(start, stop) * dt
        reception_times = t0 + sample_offsets

        padding = chunk_size - reception_times.size
        if padding:
            reception_times = np.pad(
                reception_times, (0, padding), mode="edge")
            sample_offsets = np.pad(
                sample_offsets, (0, padding), mode="edge")

        light_travel_time, direction, receiver, sender = build_link_geometry(
            reception_times, orbits, links, return_sender_position=True,
        )

        block = one_arm_time_domain_chunk(
            h_plus,
            h_cross,
            theta,
            phi,
            jnp.asarray(light_travel_time),
            jnp.asarray(direction),
            jnp.asarray(receiver),
            jnp.asarray(sender),
            jnp.asarray(sample_offsets),
            dt,
            num_integral_points=num_integral_points,
            num_taps=num_taps,
        )

        blocks.append(block[..., :stop - start] if padding else block)

    return jnp.concatenate(blocks, axis=-1)
