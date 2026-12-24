"""LISA-centric input: the waveform evaluated at t + delta_R(t).

The response is one physical quantity, so a source generated in either frame
must give the same answer, here the time-domain reference made from the
barycentric waveform. The tones are evaluated at the warped times in closed
form, window included, so nothing but the response is being tested.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import WDM
from WDM_LISAresponse.code.lisa_response.response import LISAresponse
from WDM_LISAresponse.code.utils.utils import wdm_mismatch

from conftest import MAX_LAG_L, T0

THETA, PHI = 0.9, 1.3
DT, NF, N = 4.0, 256, 2**17
SPEED_OF_LIGHT = 299792458.0


@pytest.fixture(scope="module")
def built(orbits):
    """A 30 mHz tone halfway between two bands, in both frames."""
    wdm = WDM.WDM.WDM_transform(dt=DT, Nf=NF, N=N)
    response = LISAresponse(wdm, orbits, t0=T0, max_lag_L=MAX_LAG_L,
                            num_interp_points=128)
    frequency = (np.round(3e-2 / wdm.dF) + 0.5) * wdm.dF
    times = np.arange(N) * DT

    def tone(at):
        inside = (at > 0) & (at < N*DT)
        envelope = np.where(inside, np.sin(np.pi * at / (N*DT))**4, 0.0)
        phase = 2.0 * np.pi * frequency * at
        return (jnp.asarray(envelope * np.sin(phase)),
                jnp.asarray(0.6 * envelope * np.cos(phase)))

    delay, _ = response.roemer_delay(THETA, PHI)
    ssb = tone(times)
    lisa = tone(times + np.asarray(delay))
    reference = np.asarray(response.one_arm_response_time_domain(
        THETA, PHI, *ssb, out_domain="wdm", num_taps=20))
    return (response, [wdm.dwt(h) for h in ssb], [wdm.dwt(h) for h in lisa],
            reference)


def _amplitude_error(got, reference):
    """How far the overall scale is off, which the mismatch does not see."""
    got = np.asarray(got)
    return abs(np.vdot(reference, got) / np.vdot(reference, reference) - 1.0)


def test_the_roemer_delay_is_the_projected_constellation_centre(
        response, orbits):
    """delta_R = n . x_c / c, over the three spacecraft."""
    times = T0 + np.arange(5) * 1000.0
    delay, rate = response.roemer_delay(THETA, PHI, times)

    direction = np.array([np.sin(THETA) * np.cos(PHI),
                          np.sin(THETA) * np.sin(PHI), np.cos(THETA)])
    centre = sum(orbits.compute_position(times, sc=[i])[:, 0]
                 for i in (1, 2, 3)) / 3.0
    expected = centre @ direction / SPEED_OF_LIGHT

    assert np.allclose(delay, expected, rtol=0, atol=1e-9)
    assert np.allclose(rate, np.gradient(expected, times), rtol=0, atol=1e-10)


def test_both_frames_give_the_same_response(built):
    """Every link agrees with the reference from either input."""
    response, ssb, lisa, reference = built
    from_ssb = response.response_ssb(THETA, PHI, *ssb)
    from_lisa = response.response_lisa(THETA, PHI, *lisa)

    for link in range(response.num_links):
        for got in (from_ssb, from_lisa):
            mismatch = wdm_mismatch(np.asarray(got[link]), reference[link])
            assert mismatch["mismatch"] < 1e-8


def test_the_lisa_frame_gets_the_amplitude_right(built):
    """First order overshoots by the square of the delay's rate.

    From the barycentre that rate is LISA's orbital velocity and the error
    shows; a LISA-centric waveform has already absorbed it.
    """
    response, ssb, lisa, reference = built
    from_ssb = _amplitude_error(response.response_ssb(THETA, PHI, *ssb),
                                reference)
    from_lisa = _amplitude_error(response.response_lisa(THETA, PHI, *lisa),
                                 reference)

    assert from_lisa < 1e-5
    assert from_lisa < 0.05 * from_ssb


def test_the_frame_must_match_the_waveform(built):
    """A mislabelled waveform is wrong outright, not slightly off."""
    response, _, lisa, reference = built
    got = np.asarray(response.response_ssb(THETA, PHI, *lisa))

    assert wdm_mismatch(got[0], reference[0])["mismatch"] > 0.1


def test_the_centre_does_not_depend_on_the_links_selected(wdm, orbits, response):
    """One arm still needs all three spacecraft for the centre."""
    single = LISAresponse(wdm, orbits, t0=T0, link_convention=((2, 1),))

    assert np.array_equal(single.constellation_centre,
                          response.constellation_centre)


def test_an_unknown_frame_is_refused(response, wavelet_waveform):
    """A misspelt frame fails by name rather than picking one."""
    with pytest.raises(AssertionError, match="frame must be"):
        response.one_arm_response(THETA, PHI, *wavelet_waveform,
                                  frame="heliocentric")
