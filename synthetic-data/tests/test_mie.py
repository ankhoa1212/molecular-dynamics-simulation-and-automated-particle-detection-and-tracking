import numpy as np
import pytest

from synthetic_data.mie import amplitudes, extinction_efficiency, scalar_amplitude

M_BEAD = 1.59 / 1.33  # polystyrene in water
X_BEAD = 15.19  # 2 um bead at 0.55 um vacuum wavelength: 2 pi 1.33 1.0 / 0.55

# Independent Bohren-Huffman series (the brainstorm prototype's recursion over
# spherical Bessel functions), evaluated at m = 1.59/1.33, x = 15.19.
MU_REF = np.array([1.0, 0.9, 0.5, 0.0, -0.5, -1.0])
S1_REF = np.array(
    [
        147.1464688484 + 50.0363307939j,
        8.6284447834 - 14.8055722876j,
        1.2453753992 + 3.2785582149j,
        -1.3764228036 - 2.3663841749j,
        3.6379341257 - 2.8369643305j,
        -2.6597508396 + 1.5164613741j,
    ]
)
S2_REF = np.array(
    [
        147.1464688484 + 50.0363307939j,
        7.5314474406 - 17.3527134472j,
        1.62209266 + 4.8830499219j,
        -2.8650342421 - 0.3439438337j,
        -0.1114392655 - 2.7033414018j,
        2.6597508396 - 1.5164613741j,
    ]
)


def test_amplitudes_match_independent_bohren_huffman_series():
    s1, s2 = amplitudes(M_BEAD, X_BEAD, MU_REF)
    np.testing.assert_allclose(s1, S1_REF, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(s2, S2_REF, rtol=1e-6, atol=1e-8)


def test_bead_extinction_efficiency():
    assert extinction_efficiency(M_BEAD, X_BEAD) == pytest.approx(2.55, abs=0.01)


def test_optical_theorem_fixes_the_sign_convention():
    # Bohren-Huffman: Q_ext = 4 Re S(0) / x^2 with Im S(0) > 0 for a lossless sphere.
    s0 = scalar_amplitude(M_BEAD, X_BEAD, np.array([1.0]))[0]
    assert 4 * s0.real / X_BEAD**2 == pytest.approx(extinction_efficiency(M_BEAD, X_BEAD))
    assert s0.imag > 0


def test_rayleigh_limit():
    m, x = 1.5, 0.01
    expected = 8 / 3 * x**4 * abs((m**2 - 1) / (m**2 + 2)) ** 2
    # Lossless sphere: extinction equals scattering.
    assert extinction_efficiency(m, x) == pytest.approx(expected, rel=1e-3)


def test_extinction_paradox_at_large_size():
    assert extinction_efficiency(1.2, 2000.0) == pytest.approx(2.0, abs=0.05)


def test_no_index_contrast_means_no_scattering():
    s1, s2 = amplitudes(1.0, X_BEAD, np.linspace(-1, 1, 11))
    assert np.abs(s1).max() < 1e-10 and np.abs(s2).max() < 1e-10
    assert extinction_efficiency(1.0, X_BEAD) == pytest.approx(0.0, abs=1e-12)


def test_shape_is_preserved_and_mu_is_clipped():
    mu = np.array([[1.0000001, 0.5], [0.0, -1.0000001]])
    s1, _ = amplitudes(M_BEAD, X_BEAD, mu)
    assert s1.shape == (2, 2)
    np.testing.assert_allclose(s1[0, 0], S1_REF[0], rtol=1e-6)
