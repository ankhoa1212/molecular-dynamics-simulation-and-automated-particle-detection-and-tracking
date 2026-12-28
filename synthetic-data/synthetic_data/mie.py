"""Mie scattering of one homogeneous sphere, in Bohren-Huffman conventions.

Wraps ``miepython`` (a maintained Mie package) and converts its output to the
conventions the imaging code assumes: Bohren & Huffman (1983) amplitudes for an
``exp(-i omega t)`` time dependence, whose forward amplitude has a positive
imaginary part (the optical theorem gives Q_ext = 4 Re S(0) / x^2).

``miepython``'s ``norm="wiscombe"`` amplitudes have the same magnitude but use
the opposite time convention, so they are the complex conjugate of Bohren-Huffman's.
``tests/test_mie.py`` pins this against an independent Bohren-Huffman series.
"""

from __future__ import annotations

import numpy as np
import miepython


def amplitudes(m: float, x: float, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Bohren-Huffman S1, S2 at scattering-angle cosines ``mu``.

    ``m`` is the sphere's index relative to the medium, ``x = 2 pi n_medium a / lambda``.
    ``mu`` may have any shape; the result has the same shape.
    """
    mu = np.asarray(mu, dtype=float)
    flat = np.clip(mu.ravel(), -1.0, 1.0)
    s1, s2 = miepython.S1_S2(m, x, flat, norm="wiscombe")
    return np.conj(s1).reshape(mu.shape), np.conj(s2).reshape(mu.shape)


def scalar_amplitude(m: float, x: float, mu: np.ndarray) -> np.ndarray:
    """Polarization-averaged amplitude (S1 + S2) / 2, exact in the forward direction."""
    s1, s2 = amplitudes(m, x, mu)
    return 0.5 * (s1 + s2)


def extinction_efficiency(m: float, x: float) -> float:
    """Q_ext, the extinction cross-section over the geometric cross-section."""
    return float(miepython.efficiencies_mx(m, x)[0])
