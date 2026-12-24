"""The first-order response against the time-domain reference.

Three corrections separate it from the zeroth order: the detector amplitudes
followed in time across a row and in frequency across a band, and the delay
followed across a row. At any one tiling the largest hides the others, so each
is tested where leaving it out is what limits the answer: wide bands for the
frequency correction, long rows for the time correction, and a high frequency
for the delay. All three need a tone between two band centres; on one, the
zeroth order is already at the floor.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import WDM
from WDM_LISAresponse.code.lisa_response import response_sub
from WDM_LISAresponse.code.lisa_response.response import LISAresponse
from WDM_LISAresponse.code.utils.utils import wdm_mismatch

from conftest import MAX_LAG_L, T0

THETA, PHI = 0.9, 1.3
DT = 4.0

#: (Nf, N, frequency in Hz) where each correction is the one that matters.
REGIMES = {
    "frequency": (64, 2**17, 3e-3),
    "time": (1024, 2**19, 3e-3),
    "delay": (256, 2**17, 3e-2),
}


@pytest.fixture(scope="module")
def cases(orbits):
    """One tone halfway between bands per regime, with its reference."""
    built = {}
    for name, (Nf, N, frequency) in REGIMES.items():
        wdm = WDM.WDM.WDM_transform(dt=DT, Nf=Nf, N=N)
        response = LISAresponse(wdm, orbits, t0=T0, max_lag_L=MAX_LAG_L,
                                num_interp_points=128,
                                link_convention=((2, 1),))
        frequency = (np.round(frequency / wdm.dF) + 0.5) * wdm.dF
        phase = 2.0 * np.pi * frequency * np.arange(N) * DT
        envelope = np.hanning(N)**2
        h_plus = jnp.asarray(envelope * np.sin(phase))
        h_cross = jnp.asarray(0.6 * envelope * np.cos(phase))

        reference = response.one_arm_response_time_domain(
            THETA, PHI, h_plus, h_cross, out_domain="wdm", link=0, num_taps=20)
        built[name] = (response, wdm.dwt(h_plus), wdm.dwt(h_cross),
                       np.asarray(reference))
    return built


def _mismatch(case, **kwargs):
    response, wavelet_plus, wavelet_cross, reference = case
    got = response.one_arm_response(
        THETA, PHI, wavelet_plus, wavelet_cross, link=0, **kwargs)
    return wdm_mismatch(np.asarray(got), reference)["mismatch"]


@pytest.mark.parametrize("regime", REGIMES)
def test_first_order_beats_zeroth_order(regime, cases):
    """The gain is orders of magnitude, not a marginal improvement."""
    first = _mismatch(cases[regime])

    assert first < 1e-8
    assert first < 1e-3 * _mismatch(cases[regime], order="zeroth")


@pytest.mark.parametrize("regime, row", [("time", 0), ("frequency", 1)])
def test_each_amplitude_correction_is_needed(regime, row, cases, monkeypatch):
    """Dropping one amplitude correction spoils the answer in its regime."""
    response = cases[regime][0]
    full = _mismatch(cases[regime])

    monkeypatch.setattr(response, "zero_delay_weights",
                        response.zero_delay_weights.at[row].set(0.0))

    assert _mismatch(cases[regime]) > 100.0 * full


def test_the_delay_rate_correction_is_needed(cases, monkeypatch):
    """Dropping the delay's rate spoils the answer at high frequency."""
    full = _mismatch(cases["delay"])
    apply_batch_shift = response_sub.apply_batch_shift

    monkeypatch.setattr(response_sub, "apply_batch_shift",
                        lambda *args, delay_rate: apply_batch_shift(*args))

    assert _mismatch(cases["delay"]) > 100.0 * full


def test_first_order_is_the_default(cases):
    """An unlabelled call gives the more accurate model."""
    response, wavelet_plus, wavelet_cross, _ = cases["delay"]
    default = response.one_arm_response(THETA, PHI, wavelet_plus, wavelet_cross)
    first = response.one_arm_response(THETA, PHI, wavelet_plus, wavelet_cross,
                                      order="first")

    assert np.array_equal(default, first)


def test_an_unknown_order_is_refused(cases):
    """A misspelt order fails by name rather than picking a model."""
    response, wavelet_plus, wavelet_cross, _ = cases["delay"]

    with pytest.raises(AssertionError, match="order must be"):
        response.one_arm_response(THETA, PHI, wavelet_plus, wavelet_cross,
                                  order="second")
