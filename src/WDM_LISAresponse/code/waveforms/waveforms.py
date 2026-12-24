"""Waveform generation and windowing.

Padding lives in ``utils.utils`` and is applied by the caller: it is a
property of the grid the record will be analysed on, not of the waveform, and
the two response paths need different amounts of it. Plan it with
``utils.wdm_padding_info``; then either pad the record with
``utils.apply_zero_padding``, or generate it on the padded grid directly with
the ``times`` argument of ``generate_windowed_waveform``.
"""

import numpy as np
from scipy.signal.windows import tukey
from lisaconstants import SIDEREALYEAR_J2000DAY
from typing import Dict, Optional, Any

from ..utils.utils import interpolate_uniform_grid

# Sidereal year in seconds. Matches ``few.utils.constants.YRSID_SI`` to within
# one ULP, so FEW stays an optional dependency (the ``emri`` extra): EMRI
# generators are passed in by the caller, and ``emri_generator`` imports FEW
# only when it is called.
YRSID_SI = SIDEREALYEAR_J2000DAY * 86400.0


def _get_waveform_models():
    """Return the registry mapping waveform model names to generator functions.

    Returns
    -------
    dict[str, callable]
        Mapping used by ``generate_windowed_waveform`` to dispatch to the
        selected waveform generator.
    """
    return {
        "monochromatic": generate_waveform_monochromatic,
        "linear_freq": generate_waveform_linear_freq,
        "galactic_binary": generate_waveform_galactic_binary,
        "emri": generate_waveform_emri,
    }


def _get_window_functions():
    """Return the registry mapping window names to windowing functions.

    Windows taper; they do not pad. Padding is a separate, explicit step in
    ``utils.utils``, so nothing here implies any.

    Returns
    -------
    dict[str, callable]
        Mapping used to apply the selected window function to plus/cross
        polarizations.
    """
    return {
        "tukey": apply_tukey_window,
    }


def generate_windowed_waveform(
    waveform_model: str,
    t_signal: float,
    dt: float,
    T_obs: Optional[float] = None,
    N: Optional[int] = None,
    *,
    model_kwargs: Optional[Dict[str, Any]] = None,
    window_function: Optional[str] = None,
    window_kwargs: Optional[Dict[str, Any]] = None,
    times=None,
    roemer_delay=None,
):
    r"""
    Generate a waveform, optionally tapered, in barycentric or LISA time.

    ``t_signal``, ``dt`` and ``N`` (or ``T_obs``) describe the signal in barycentric
    time: where it starts and ends, and with it the taper and the phase origin.
    By default that is also the output,

    .. math::

        t_k = t_\mathrm{signal} + k \delta t ,

    with no padding; add it with ``utils.apply_zero_padding``.

    With ``times`` the same signal is returned on that grid instead, and is
    zero wherever the grid lies outside it. Given a padded grid, such as
    ``LISAresponse.times``, the output needs no further padding.

    With ``roemer_delay`` as well, the output is LISA-centric: the tapered
    signal as a function of time at the constellation centre,

    .. math::

        h_R(t) = W\left(t+\delta_R(t)\right) h\left(t+\delta_R(t)\right) ,

    which is the input for ``LISAresponse`` with ``frame="lisa"``, at the sky
    position ``roemer_delay`` was computed for. It starts and ends up to
    :math:`|\delta_R|`, about 500 s, away from where the barycentric signal
    does, so ``times`` should include padding.

    On a given grid the analytic models are evaluated at the times needed. An
    ``"emri"`` is generated on its own uniform grid and interpolated with
    ``utils.interpolate_uniform_grid``; the taper is applied afterwards, so it
    is exact for every model.

    Parameters
    ----------
    waveform_model : string
        Name of the waveform model to generate: ``"monochromatic"``,
        ``"linear_freq"`` or ``"emri"``.
    t_signal : float [seconds]
        starting time for the signal. Not the start of the padded grid, which is
        the ``t0`` of ``LISAresponse``.
    dt : float [sec]
        time step for the generated waveform
    T_obs : float [years]
        observational time in years. Give this or ``N``, not both.
    N : int
        number of data samples. Give this or ``T_obs``, not both.
    model_kwargs : dict
        parameters of the particular model
    window_function : string
        parameter determining the type of window function, or ``None``
    window_kwargs : dict
        parameters of the window function application, for example ``alpha``
        for the Tukey taper
    times : None or ndarray [seconds]
        Absolute times of the output samples. ``None`` returns the signal's own
        samples. Optional.
    roemer_delay : None or ndarray [seconds]
        :math:`\delta_R` at ``times``, from ``LISAresponse.roemer_delay``.
        ``None`` for a barycentric waveform. Needs ``times``. Optional.

    Returns
    -------
    times : ndarray
        times of the output samples in seconds: ``times`` if given, otherwise
        generated using dt and either N, or T_obs
    h_plus : ndarray
        windowed plus polarised signal, shaped like times.
    h_cross : ndarray
        windowed cross polarised signal, shaped like times.
    """

    #generate the time series for intial input 

    if dt <= 0:
        raise ValueError("dt must be positive.")
    
    if T_obs is not None and T_obs <= 0:
        raise ValueError("T_obs must be positive.")

    if T_obs is None and N is None:
        raise ValueError("Either T_obs or N must be provided.")

    if T_obs is not None and N is not None:
        raise ValueError("Provide only one of T_obs or N, not both.")

    if T_obs is not None:
        T_sec = T_obs * YRSID_SI
        N = int(np.floor(T_sec / dt))

    if N is None or N < 2:
        raise ValueError("At least two samples are required, so N must be >= 2.")

    if roemer_delay is not None and times is None:
        raise ValueError("roemer_delay needs times, the samples it is given at.")

    #generate the waveform
    
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)

    waveform_models = _get_waveform_models()
    try:
        model_fn = waveform_models[waveform_model]
    except KeyError:
        raise ValueError(f"Waveform model '{waveform_model}' is not available.")
    
    window_kwargs = {} if window_kwargs is None else dict(window_kwargs)

    if window_function is not None:
        window_functions = _get_window_functions()
        try:
            window_fn = window_functions[window_function]
        except KeyError:
            raise ValueError(f"Window function '{window_function}' is not available.")

    if times is not None:
        times = np.asarray(times)
        signal_times = times if roemer_delay is None else times + np.asarray(roemer_delay)
        h_plus, h_cross = _signal_at(
            signal_times, waveform_model, model_fn, model_kwargs, t_signal, dt, N)
        t_end = t_signal + (N - 1) * dt
        if window_function is None:
            window = (signal_times >= t_signal) & (signal_times <= t_end)
        else:
            window = tukey_at(signal_times, t_signal, t_end, **window_kwargs)
        return times, window * h_plus, window * h_cross

    times = t_signal + np.arange(N) * dt
    h_plus, h_cross = model_fn(times=times, **model_kwargs)

    #apply windowing
    if window_function is not None:
        h_plus, h_cross = window_fn(h_plus, h_cross, **window_kwargs)

    return times, h_plus, h_cross


def _signal_at(signal_times, waveform_model, model_fn, model_kwargs, t_signal, dt, N):
    """The untapered signal of ``t_signal``, ``dt``, ``N`` at any barycentric times.

    Parameters
    ----------
    signal_times : ndarray [seconds]
        Barycentric times to evaluate the signal at.
    waveform_model : string
        Name of the model ``model_fn`` generates.
    model_fn : callable
        Generator from ``_get_waveform_models``.
    model_kwargs : dict
        Parameters of the model.
    t_signal, dt, N : float, float, int
        Start [seconds], time step [seconds] and number of samples.

    Returns
    -------
    h_plus, h_cross : ndarray
        Polarisations, shaped like signal_times. Meaningless outside the
        signal, where the caller sets them to zero.
    """
    t_end = t_signal + (N - 1) * dt

    if waveform_model == "emri":
        # held to the signal's span, outside which the caller zeroes it anyway
        inside = np.clip(signal_times, t_signal, t_end)[np.newaxis]
        return tuple(
            np.asarray(interpolate_uniform_grid(
                np.asarray(h)[np.newaxis], t_signal, dt, inside, extrapolate=True))[0]
            for h in model_fn(times=t_signal + np.arange(N) * dt, **model_kwargs))

    # An argument left at None takes the model's default, which for a phase
    # origin is read off the times: name the signal's own ends instead.
    origins = {"galactic_binary": dict(t_ref=t_signal),
               "linear_freq": dict(t_span=(t_signal, t_end))}
    given = {name: value for name, value in model_kwargs.items()
             if value is not None}
    return model_fn(times=signal_times,
                    **{**origins.get(waveform_model, {}), **given})


def waveform_polarisations(A_plus, A_cross, phase):
    """
    This is for a sine wave signal.

    Parameters
    ----------
    A_plus : float
        plus polarisation amplitude [strain]
    A_cross : float
        cross polarisation amplitude [strain]
    phase : ndarray [rad]
        phase of the gravitational wave phi(t)
    

    Returns
    -------
    h_plus : ndarray
        plus polarised signal, shaped like time.
    h_cross : ndarray
        cross polarised signal, shaped like time.
    """
    h_plus = A_plus * np.cos(phase)
    h_cross = A_cross * np.sin(phase)
    return h_plus, h_cross

def generate_waveform_monochromatic(times, A_plus, A_cross, f, phi_0):
    """
    Generates a monochromatic input waveform.

    Parameters
    ----------
    times : ndarray 
        numpy array of times for sampling
    A_plus : float
        plus polarisation amplitude [strain]
    A_cross : float
        cross polarisation amplitude [strain]
    f : float
        GW frequency [Hz]
    phi_0 : float
        phase angle [rad]

    Returns
    -------
    h_plus : ndarray
        plus polarised signal, shaped like times
    h_cross : ndarray
        cross polarised signal, shaped like times
    """
    phase = 2.0*np.pi * f * times + phi_0

    h_plus, h_cross = waveform_polarisations(A_plus, A_cross, phase)

    return h_plus, h_cross

def generate_waveform_linear_freq(times, A_plus, A_cross, f_start, f_end, phi_0,
                                  t_span=None):
    """
    Generates an input sine waveform sweeping linearly from f_start to f_end.

    The chirp rate is fixed so the instantaneous frequency reaches ``f_end`` at
    the *last sample*, not at any nominal observation time.

    Parameters
    ----------
    times : ndarray 
        numpy array of times for sampling
    A_plus : float
        plus polarisation amplitude [strain]
    A_cross : float
        cross polarisation amplitude [strain]
    f_start : float
        starting GW frequency [Hz]
    f_end : float
        ending GW frequency [Hz]
    phi_0 : float
        phase angle at the start of the sweep [rad]
    t_span : tuple of float [seconds]
        absolute times at which the sweep is at f_start and at f_end.
        Defaults to the first and last of times.

    Returns
    -------
    h_plus : ndarray
        plus polarised signal, shaped like times
    h_cross : ndarray
        cross polarised signal, shaped like times
    """

    if len(times) < 2 or times[-1] == times[0]:
        raise ValueError("linear_freq waveform requires at least two distinct time samples.")
    
    t0, t1 = (times[0], times[-1]) if t_span is None else t_span
    k = (f_end - f_start) / (t1 - t0)          # Hz/s

    tau = times - t0                                 # time since start
    phase = phi_0 + 2*np.pi*(f_start*tau + 0.5*k*tau**2)

    h_plus, h_cross = waveform_polarisations(A_plus, A_cross, phase)

    return h_plus, h_cross

def generate_waveform_galactic_binary(times, amp, f, fdot, iota, phi0, psi,
                                      t_ref=None):
    r"""
    Generates a galactic binary: a slowly chirping, inclined, polarised source.

    .. math::

        \Phi(t) = 2\pi \left[ f \tau
            + \tfrac{1}{2} \dot{f} \tau^2 \right] + \phi_0 ,
        \qquad \tau = t - t_{\mathrm{ref}} ,

    with source-frame polarisations
    :math:`h^S_+ = A(1 + \cos^2\iota)\cos\Phi` and
    :math:`h^S_\times = 2 A \cos\iota \sin\Phi`, rotated into the SSB frame by
    :math:`\psi`:

    .. math::

        h_+ = h^S_+ \cos 2\psi - h^S_\times \sin 2\psi , \qquad
        h_\times = h^S_+ \sin 2\psi + h^S_\times \cos 2\psi .

    This is ``monochromatic`` with a chirp and a source parametrisation: set
    :math:`\dot{f} = 0` and the two agree, with
    :math:`A_+ = A(1 + \cos^2\iota)` and :math:`A_\times = 2A\cos\iota` up to
    the :math:`\psi` rotation. Both are kept because they are asked different
    questions - one is a test tone with the amplitudes set directly, the other
    a source with an inclination.

    Parameters
    ----------
    times : ndarray [seconds]
        numpy array of times for sampling. Absolute, on the same timeline as
        the response's ``t0``. Need not be uniformly spaced.
    amp : float
        overall strain amplitude
    f : float
        GW frequency at ``t_ref`` [Hz]
    fdot : float
        frequency derivative [Hz/s]
    iota : float
        inclination [rad]
    phi0 : float
        phase at ``t_ref`` [rad]
    psi : float
        polarisation angle [rad]
    t_ref : float [seconds]
        phase origin: the absolute time at which the phase is ``phi0``.
        Defaults to ``times[0]``. See ``Notes``.

    Returns
    -------
    h_plus : ndarray
        plus polarised signal, shaped like times
    h_cross : ndarray
        cross polarised signal, shaped like times

    Notes
    -----
    ``t_ref`` is an argument rather than an implied zero because a source is
    generated at a realistic epoch. At :math:`t_0 = 3.15\times10^7` s the first
    sample already carries :math:`2\pi f t_0 \approx 10^6` rad, and a generator
    that silently measured phase from zero would disagree with one that did not
    by that much.

    It cannot be left to a downstream alignment step to absorb. A phase
    measurement recovers an offset only modulo :math:`1/f`, which for a
    millihertz source is a few hundred seconds, whereas the antenna-pattern
    envelope varies over a year. A gross origin error would wrap to a
    harmless-looking sub-cycle offset in the carrier while leaving the
    modulation misaligned, and nothing downstream would say so.

    The :math:`\dot{f}` term is insensitive to the choice: at
    :math:`\dot{f} = 10^{-16}` Hz/s, shifting the origin by
    :math:`3\times10^{7}` s moves the frequency by :math:`3\times10^{-9}` Hz.
    The sensitivity is all in the linear phase.

    :math:`\psi` is applied here rather than by the response, so
    :math:`\psi = 0` means :math:`h_+` aligned with :math:`\hat{u}` as
    ``lisa_response.response_sub.build_sky_basis`` defines it - the rotation
    above is the inverse of rotating that basis about the propagation
    direction, and the triad is right-handed about it. The overall sign and
    whether the :math:`(1 + \cos^2\iota)` carries a half multiply both
    polarisations equally and normalise away; the :math:`\psi` rotation is the
    one that mixes them, so a sign error there survives.
    """
    times = np.asarray(times, dtype=float)

    if times.ndim != 1 or times.size < 2:
        raise ValueError(
            f"times must be a 1D array with at least two samples, got shape "
            f"{times.shape}."
        )

    origin = float(times[0]) if t_ref is None else float(t_ref)
    tau = times - origin

    phase = 2.0 * np.pi * (f * tau + 0.5 * fdot * tau * tau) + phi0

    cos_iota = np.cos(iota)
    h_source_plus, h_source_cross = waveform_polarisations(
        amp * (1.0 + cos_iota * cos_iota), 2.0 * amp * cos_iota, phase,
    )

    cos_2psi = np.cos(2.0 * psi)
    sin_2psi = np.sin(2.0 * psi)

    h_plus = h_source_plus * cos_2psi - h_source_cross * sin_2psi
    h_cross = h_source_plus * sin_2psi + h_source_cross * cos_2psi

    return h_plus, h_cross


def generate_waveform_emri(
    times,
    td_gen,
    m1,
    m2,
    a,
    p0,
    e0,
    x0,
    dist,
    qK,
    phiK,
    Phi_phi0,
    Phi_theta0,
    Phi_r0,
    eps,
    qS=None,
    phiS=None,
    theta=None,
    phi=None,
):
    """
    Generate a FEW EMRI waveform on the sampling implied by `times`.

    The result is forced to ``len(times)``, and both directions of that are
    expected rather than exceptional. FEW returns a *longer* series when its
    ``pad_output``/``odd_len`` settings overshoot the requested duration, and a
    *shorter* one when the inspiral plunges before ``T_obs`` is up - a physical
    outcome, not an error. Long output is truncated, short output is zero
    filled, which is the correct continuation in both cases.

    Parameters
    ----------
    times : ndarray
        Uniformly sampled time array.
    td_gen : FEW waveform generator
        Example: GenerateEMRIWaveform(...)
    ...
    Returns
    -------
    h_plus : ndarray
    h_cross : ndarray
    """
    times = np.asarray(times)

    if times.ndim != 1 or len(times) < 2:
        raise ValueError("times must be a 1D array with at least two samples.")

    dt = times[1] - times[0]
    if not np.allclose(np.diff(times), dt):
        raise ValueError("EMRI waveform generation requires uniformly sampled times.")

    qS_eff = theta if theta is not None else qS
    phiS_eff = phi if phi is not None else phiS

    if qS_eff is None or phiS_eff is None:
        raise ValueError("Provide sky location as either (qS, phiS) or (theta, phi).")

    T_obs = len(times) * dt / YRSID_SI

    waveform_kwargs = {
        "T": T_obs,
        "dt": dt,
        "mode_selection_threshold": eps,
    }

    parameters = [
        m1, m2, a, p0, e0, x0,
        dist, qS_eff, phiS_eff, qK, phiK,
        Phi_phi0, Phi_theta0, Phi_r0,
    ]

    waveform_td = td_gen(*parameters, **waveform_kwargs)

    h_plus = np.asarray(waveform_td[0])
    h_cross = np.asarray(waveform_td[1])

    N = len(times)
    h_plus = h_plus[:N]
    h_cross = h_cross[:N]

    if len(h_plus) < N:
        pad = N - len(h_plus)
        h_plus = np.pad(h_plus, (0, pad), mode="constant")
        h_cross = np.pad(h_cross, (0, pad), mode="constant")

    return h_plus, h_cross


def emri_generator(**kwargs):
    r"""
    Build FEW's Kerr eccentric equatorial EMRI generator, memory-light.

    The ``td_gen`` that ``generate_waveform_emri`` takes: FEW's
    ``GenerateEMRIWaveform("FastKerrEccentricEquatorialFlux", ...)``, with its
    amplitude table memory-mapped rather than read into memory. The waveforms
    are bit-identical, at about a quarter of the peak memory - 1.5 GB against
    6.4 GB - and a generator that builds in a third of the time. See
    ``few_memmap`` for how.

    Needs FEW, ``pip install WDM_LISAresponse[emri]``. It is imported here,
    not at the top of the module, so nothing else in the package needs it.

    Parameters
    ----------
    **kwargs : dict
        Passed to ``GenerateEMRIWaveform``. They override the defaults
        ``sum_kwargs=dict(pad_output=True, odd_len=True)`` and
        ``force_backend="cpu"``. ``return_list=True`` is always set, because
        ``generate_waveform_emri`` reads the two polarisations as a list.
        Optional.

    Returns
    -------
    td_gen : few.waveform.GenerateEMRIWaveform
        The generator, ready to pass as ``td_gen``.
    """
    from few.waveform import GenerateEMRIWaveform

    from .few_memmap import MemmapKerrEccentricEquatorialFlux

    settings = dict(sum_kwargs=dict(pad_output=True, odd_len=True),
                    force_backend="cpu")
    settings.update(kwargs)

    return GenerateEMRIWaveform(MemmapKerrEccentricEquatorialFlux,
                                return_list=True, **settings)


def apply_tukey_window(h_plus, h_cross, alpha, **_):
    """Apply a Tukey window to plus/cross waveform polarizations.

    Parameters
    ----------
    h_plus : ndarray
        Plus polarization time series.
    h_cross : ndarray
        Cross polarization time series.
    alpha : float
        Tukey window shape parameter in ``[0, 1]``.
    **_ : dict
        Additional unused keyword arguments accepted for compatibility with
        generic window-calling paths.

    Returns
    -------
    tuple[ndarray, ndarray]
        Windowed ``(h_plus, h_cross)`` arrays.
    """
    # scipy clips alpha silently, turning a typo into a rectangular or Hann
    # window rather than an error.
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"Tukey alpha must lie in [0, 1], got {alpha}.")

    w = tukey(len(h_plus), alpha=alpha)
    return w * h_plus, w * h_cross


def tukey_at(times, t_start, t_end, alpha):
    r"""
    The Tukey window of a record at arbitrary times, zero outside it.

    Agrees with the window of ``apply_tukey_window`` at the record's own
    samples, the first at ``t_start`` and the last at ``t_end``.

    Parameters
    ----------
    times : ndarray [seconds]
        Times at which to evaluate the window.
    t_start, t_end : float [seconds]
        First and last sample of the record.
    alpha : float
        Tukey window shape parameter in ``[0, 1]``.

    Returns
    -------
    window : ndarray
        The window, shaped like times.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"Tukey alpha must lie in [0, 1], got {alpha}.")

    # fraction of the record between each time and the nearer end
    position = (np.asarray(times) - t_start) / (t_end - t_start)
    from_edge = np.minimum(position, 1.0 - position)
    if float(alpha) == 0.0:
        return np.where(from_edge >= 0.0, 1.0, 0.0)

    ramp = np.clip(2.0 * from_edge / alpha, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * ramp))


def tukey_taper_samples(n_samples, alpha):
    r"""Samples the Tukey taper covers at each end of a record.

    What ``utils.wdm_padding_info`` takes as ``taper_samples``, so the cut can
    drop the tapered rows along with the padding. It mirrors ``scipy``'s
    convention: each ramp is :math:`\lfloor \alpha (n-1)/2 \rfloor + 1`
    samples, every one below unity except, when :math:`\alpha (n-1)/2` is an
    integer, the last - so the count errs by at most one sample, on the side
    of cutting more. Everything between the two ramps is exactly one.

    Parameters
    ----------
    n_samples : int
        Length of the record the window was applied to, unpadded.
    alpha : float
        Tukey window shape parameter in ``[0, 1]``. Zero is no taper.

    Returns
    -------
    samples : int
        Ramp length at each end, in samples; zero when ``alpha`` is zero.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"Tukey alpha must lie in [0, 1], got {alpha}.")

    # scipy returns a rectangular window for alpha <= 0 rather than
    # evaluating the ramp, which the formula below would count as one sample.
    if float(alpha) == 0.0:
        return 0

    return int(np.floor(float(alpha) * (int(n_samples) - 1) / 2.0)) + 1
