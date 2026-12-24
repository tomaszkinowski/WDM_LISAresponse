"""The two lag sums behind the amplitude corrections.

``zero_delay_sums`` returns the coefficients of a waveform measured from the
centre of each pixel, in time and in frequency. Both are plain transforms of a
modified waveform, so they are checked against transforms that use none of the
filters, and then element by element against the overlap integrals.

Only a finite lag range is summed, so agreement is limited by the filter tails
beyond it: about 4e-4 in time and 2e-5 in frequency at L = 25. Bands next to m = 0 are left out: the overlaps used are those of the
atoms with m > 0.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from WDM_LISAresponse.code.lisa_response.response_sub import (
    build_zero_delay_weights, zero_delay_sums,
)

#: Output bands whose neighbours all have m > 0.
BANDS = slice(2, -1)


@pytest.fixture(scope="module")
def signal(wdm):
    """Noise in the middle bands, under a Gaussian that vanishes at the ends."""
    noise = np.random.default_rng(7).normal(size=wdm.N)
    freqs = np.fft.rfftfreq(wdm.N, wdm.dt)
    in_band = (freqs > 4.*wdm.dF) & (freqs < (wdm.Nf - 4.)*wdm.dF)
    times = np.arange(wdm.N) * wdm.dt
    envelope = np.exp(-0.5*((times - times.mean())/(0.08*wdm.N*wdm.dt))**2)
    return envelope * np.fft.irfft(in_band*np.fft.rfft(noise), wdm.N)


@pytest.fixture(scope="module")
def offsets_from_transforms(wdm, signal):
    """Both sums from transforms: DWT[t h] - t_n DWT[h], DWT[|f| h] - f_m DWT[h]."""
    times = np.arange(wdm.N) * wdm.dt
    freqs = np.fft.rfftfreq(wdm.N, wdm.dt)
    times_freq = np.fft.irfft(freqs*np.fft.rfft(signal), wdm.N)

    dwt = lambda x: np.asarray(wdm.dwt(jnp.asarray(x)))
    grid = dwt(signal)
    rows = np.arange(wdm.Nt)[:, np.newaxis] * wdm.dT
    bands = np.arange(wdm.Nf)[np.newaxis, :] * wdm.dF
    return dwt(times*signal) - rows*grid, dwt(times_freq) - bands*grid


def _errors(wdm, signal, expected, max_lag_L):
    """Relative L2 error of each sum at one lag range."""
    sums = zero_delay_sums(build_zero_delay_weights(wdm, max_lag_L),
                           wdm.dwt(jnp.asarray(signal)))
    return [np.linalg.norm((np.asarray(a) - b)[:, BANDS])
            / np.linalg.norm(b[:, BANDS]) for a, b in zip(sums, expected)]


def test_the_sums_are_transforms_of_the_modified_waveform(
        wdm, signal, offsets_from_transforms):
    """The lag sums reproduce t h and |f| h, measured from each pixel."""
    time_error, freq_error = _errors(wdm, signal, offsets_from_transforms, 25)
    assert time_error < 1e-3
    assert freq_error < 1e-4


def test_the_error_falls_with_the_lag_range(
        wdm, signal, offsets_from_transforms):
    """What is left over is the truncated lag range, not a wrong term."""
    short = _errors(wdm, signal, offsets_from_transforms, 8)
    long = _errors(wdm, signal, offsets_from_transforms, 25)
    assert long[0] < 0.1*short[0]
    assert long[1] < 0.1*short[1]


@pytest.mark.parametrize("n_in, m_in", [(32, 6), (32, 7), (33, 6), (33, 7)])
def test_each_element_is_its_overlap_integral(n_in, m_in, wdm):
    """A single input atom returns one overlap per output pixel.

    The four atoms cover both parities of n and m, on which the signs depend.
    """
    impulse = jnp.zeros((wdm.Nt, wdm.Nf)).at[n_in, m_in].set(1.)
    time_offset, freq_offset = map(np.asarray, zero_delay_sums(
        build_zero_delay_weights(wdm, 25), impulse))

    times, freqs = np.asarray(wdm.times), np.asarray(wdm.freqs)
    df = freqs[1] - freqs[0]
    atom, atom_fd = np.asarray(wdm.gnm(n_in, m_in)), np.asarray(wdm.Gnm(n_in, m_in))

    for n_out in range(n_in - 4, n_in + 5):
        for m_out in range(m_in - 2, m_in + 3):
            out = np.asarray(wdm.gnm(n_out, m_out))
            out_fd = np.asarray(wdm.Gnm(n_out, m_out))
            in_time = np.sum((times - n_out*wdm.dT)*atom*out) * wdm.dt
            in_freq = np.sum((np.abs(freqs) - m_out*wdm.dF)
                             * np.real(atom_fd*np.conj(out_fd))) * df
            assert abs(time_offset[n_out, m_out] - in_time) < 1e-6*wdm.dT
            assert abs(freq_offset[n_out, m_out] - in_freq) < 1e-6*wdm.dF
