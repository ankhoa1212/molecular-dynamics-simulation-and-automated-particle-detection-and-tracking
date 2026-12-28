"""Partially coherent bead library: build, save, load, look up (U5).

Each entry is the brightfield image of one bead, normalized to a background of 1, at
a focal-plane depth z (um, focal plane minus bead centre; positive is toward the
objective), a condenser NA, and an illumination offset (NA units, along +x).

Physics (scalar, Abbe):
- One illumination direction ``t`` (a point of the condenser disk, in NA units) and one
  wavelength give a coherent image ``|1 + U_s|^2``. The scattered field's angular
  spectrum is the Mie amplitude ``S = (S1 + S2) / 2`` at the angle between ``t`` and each
  scattered direction, passed by the objective up to the collection NA
  (``collection_na_fraction`` x n_medium; the formula is singular exactly at n_medium)
  and propagated to the focal plane.
- The partially coherent image averages coherent images over a disk of directions (the
  condenser aperture, radius ``nac``) and over the wavelength band. Off-axis illumination
  is that disk's centre moved to ``offset``; it shifts the bright spot within the bead,
  as in the real videos. It also displaces a defocused bead's whole image, by about
  depth x tan(tilt); ``Library.prepared`` takes that part out, so the crop centre is
  where the bead is seen.
- Every direction is computed once and added to every entry whose disk contains it.
"""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import scipy.fft as sfft
from scipy import ndimage as ndi

from synthetic_data.appearance import light_ring, radial_profile
from synthetic_data.config import ConfigError, get
from synthetic_data.files import atomic_savez
from synthetic_data.mie import scalar_amplitude

LIBRARY_VERSION = 1


@dataclass(frozen=True)
class LibrarySpec:
    """Everything that determines a library's contents."""

    n_particle: float
    n_medium: float
    bead_radius_um: float
    pixel_um: float
    collection_na: float
    wavelengths_um: tuple[float, ...]
    depths_um: tuple[float, ...]
    condenser_nas: tuple[float, ...]
    offsets_na: tuple[float, ...]
    tilt_spacing_na: float
    canvas_px: int
    crop_px: int
    version: int = LIBRARY_VERSION

    @classmethod
    def from_config(cls, cfg: dict) -> "LibrarySpec":
        lib = get(cfg, "library")
        lo, hi = get(cfg, "optics.wavelength_band_um")
        n_wl = get(cfg, "optics.wavelength_samples")
        # Midpoints of equal sub-bands: a flat spectrum over [lo, hi].
        wavelengths = tuple(lo + (hi - lo) * (i + 0.5) / n_wl for i in range(n_wl))
        z0, z1 = lib["depth_um"]
        n_z = int(round((z1 - z0) / lib["depth_step_um"])) + 1
        spacing = lib["tilt_spacing_na"]
        offsets = tuple(float(o) for o in lib["offsets_na"])
        for o in offsets:
            if abs(o / spacing - round(o / spacing)) > 1e-9:
                raise ConfigError(
                    f"library.offsets_na value {o} must be a multiple of tilt_spacing_na {spacing}"
                )
        crop = int(lib["crop_px"])
        if crop % 2 == 0:
            raise ConfigError("library.crop_px must be odd so the bead sits on a pixel")
        n_m = get(cfg, "optics.n_medium")
        return cls(
            n_particle=get(cfg, "optics.n_particle"),
            n_medium=n_m,
            bead_radius_um=get(cfg, "optics.bead_radius_um"),
            pixel_um=get(cfg, "scale.pixel_um"),
            collection_na=min(get(cfg, "optics.objective_na"), n_m)
            * get(cfg, "optics.collection_na_fraction"),
            wavelengths_um=tuple(round(w, 6) for w in wavelengths),
            depths_um=tuple(round(float(z), 6) for z in np.linspace(z0, z1, n_z)),
            condenser_nas=tuple(float(v) for v in lib["condenser_na"]),
            offsets_na=offsets,
            tilt_spacing_na=spacing,
            canvas_px=int(lib["canvas_px"]),
            crop_px=crop,
        )

    def metadata(self) -> dict:
        return asdict(self)


# --- Coherent imaging -----------------------------------------------------------------


def _amplitude_table(m: float, x: float, n: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """S((S1 + S2) / 2) tabulated on scattering angle, fine enough near forward."""
    theta = np.linspace(0.0, math.pi, n)
    return theta, scalar_amplitude(m, x, np.cos(theta))


def coherent_stack(
    spec: LibrarySpec,
    wavelength_um: float,
    tilt_na: tuple[float, float],
    table: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Coherent bead intensity (background 1), shape (n_depths, crop, crop)."""
    n = spec.canvas_px
    dx = spec.pixel_um
    k = 2 * math.pi * spec.n_medium / wavelength_um
    kk = 2 * math.pi * np.fft.fftfreq(n, dx)
    kx, ky = np.meshgrid(kk, kk)
    tx, ty = (2 * math.pi * t / wavelength_um for t in tilt_na)
    kz_in = math.sqrt(k**2 - tx**2 - ty**2)
    qx, qy = kx + tx, ky + ty  # physical transverse wavevector of the scattered light
    q2 = qx**2 + qy**2
    inside = q2 <= (2 * math.pi * spec.collection_na / wavelength_um) ** 2
    kz = np.sqrt(np.clip(k**2 - q2, 0, None))
    mu = np.clip((qx * tx + qy * ty + kz * kz_in) / k**2, -1.0, 1.0)
    theta_grid, s_table = table
    theta = np.arccos(mu[inside])
    s = np.interp(theta, theta_grid, s_table.real) + 1j * np.interp(theta, theta_grid, s_table.imag)
    spectrum = np.zeros((n, n), dtype=np.complex128)
    spectrum[inside] = -s / (2 * math.pi * k * kz[inside])
    # Put the bead at the canvas centre pixel; scale the inverse FFT to the integral.
    x0 = -(n // 2) * dx
    dk = kk[1] - kk[0]
    spectrum *= np.exp(1j * (kx + ky) * x0) * (n * n * dk * dk)
    depths = np.asarray(spec.depths_um)
    propagate = np.exp(1j * (kz - kz_in)[None, :, :] * depths[:, None, None])
    fields = sfft.ifft2((spectrum[None] * propagate).astype(np.complex64), workers=-1)
    half = spec.crop_px // 2
    c = n // 2
    crop = fields[:, c - half : c + half + 1, c - half : c + half + 1]
    return (np.abs(1 + crop) ** 2).astype(np.float64)


def tilt_grid(spec: LibrarySpec, reach: float | None = None) -> np.ndarray:
    """Hex grid of illumination directions (NA units) covering every entry's disk.

    Rows sit at y = j * s * sqrt(3)/2 with x offset by s/2 on odd rows, so (o, 0) is a
    grid point for every offset o that is a multiple of s.
    """
    s = spec.tilt_spacing_na
    reach = max(spec.condenser_nas) if reach is None else reach
    x_lo = min(spec.offsets_na) - reach
    x_hi = max(spec.offsets_na) + reach
    rows = int(math.ceil(reach / (s * math.sqrt(3) / 2))) + 1
    points = []
    for j in range(-rows, rows + 1):
        y = j * s * math.sqrt(3) / 2
        shift = 0.5 * s if j % 2 else 0.0
        i0 = int(math.floor((x_lo - shift) / s)) - 1
        i1 = int(math.ceil((x_hi - shift) / s)) + 1
        for i in range(i0, i1 + 1):
            points.append((i * s + shift, y))
    pts = np.array(points)
    keep = np.zeros(len(pts), dtype=bool)
    for o in spec.offsets_na:
        keep |= np.hypot(pts[:, 0] - o, pts[:, 1]) <= reach + 1e-9
    return pts[keep]


def disk_weight(distance_na: np.ndarray, radius_na: float, spacing_na: float) -> np.ndarray:
    """Fraction of a direction's grid cell inside a disk: 1 inside, 0 outside, a linear
    ramp one cell wide across the edge. An antialiased edge keeps a hex-sampled disk
    close to round, so on-axis beads stay rotationally symmetric."""
    if radius_na <= 0:
        return (distance_na <= 1e-9).astype(float)
    return np.clip((radius_na - distance_na) / spacing_na + 0.5, 0.0, 1.0)


def build(spec: LibrarySpec, log=None) -> np.ndarray:
    """Images, shape (n_depths, n_condenser_na, n_offsets, crop, crop), background 1."""
    reach = max(spec.condenser_nas) + 0.5 * spec.tilt_spacing_na
    tilts = tilt_grid(spec, reach)
    shape = (len(spec.depths_um), len(spec.condenser_nas), len(spec.offsets_na))
    total = np.zeros(shape + (spec.crop_px, spec.crop_px))
    weights = np.zeros((len(tilts),) + shape[1:])
    for b, o in enumerate(spec.offsets_na):
        distance = np.hypot(tilts[:, 0] - o, tilts[:, 1])
        for a, nac in enumerate(spec.condenser_nas):
            weights[:, a, b] = disk_weight(distance, nac, spec.tilt_spacing_na)
    norm = weights.sum(axis=0)
    if np.any(norm == 0):
        raise ConfigError("a library entry's condenser disk contains no illumination direction")
    m = spec.n_particle / spec.n_medium
    for w_i, wavelength in enumerate(spec.wavelengths_um):
        table = _amplitude_table(m, 2 * math.pi * spec.n_medium * spec.bead_radius_um / wavelength)
        for t_i, t in enumerate(tilts):
            w = weights[t_i]
            if not w.any():
                continue
            stack = coherent_stack(spec, wavelength, (t[0], t[1]), table)
            for a, b in zip(*np.nonzero(w)):
                total[:, a, b] += w[a, b] * stack
            if log and t_i % 50 == 0:
                log(
                    f"wavelength {w_i + 1}/{len(spec.wavelengths_um)}, "
                    f"direction {t_i + 1}/{len(tilts)}"
                )
    total /= norm[None, :, :, None, None] * len(spec.wavelengths_um)
    return total.astype(np.float32)


# --- Storage and lookup ---------------------------------------------------------------


class Library:
    """A built library held in memory, with interpolating lookup."""

    def __init__(
        self,
        spec: LibrarySpec,
        images: np.ndarray,
        spot_shift_px: np.ndarray | None = None,
        light_ring: np.ndarray | None = None,
    ):
        expected = (
            len(spec.depths_um),
            len(spec.condenser_nas),
            len(spec.offsets_na),
            spec.crop_px,
            spec.crop_px,
        )
        if images.shape != expected:
            raise ValueError(f"library images have shape {images.shape}, expected {expected}")
        self.spec = spec
        self.images = images
        self.depths = np.asarray(spec.depths_um)
        self.spot_shift_px = spot_shift_px
        self.light_ring = light_ring

    def save(self, path: Path) -> None:
        """Store the spec and images only; ``prepared`` derives the sweeps after loading."""
        metadata = np.array(json.dumps(self.spec.metadata()))
        atomic_savez(path, compressed=True, images=self.images, metadata=metadata)

    @staticmethod
    def read_spec(path: Path, expected: LibrarySpec | None = None) -> LibrarySpec:
        """The spec of the library file at ``path``, refused if it isn't ``expected``. Reads
        no images, so callers can check a library before starting long work."""
        try:
            with np.load(path) as data:
                meta = json.loads(str(data["metadata"]))
        except (zipfile.BadZipFile, EOFError, ValueError, KeyError) as error:
            raise ConfigError(
                f"{path} is not a readable bead library ({error}); rerun "
                "`python -m synthetic_data.cli build-library`"
            ) from error
        spec = LibrarySpec(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta.items()})
        if expected is not None and spec != expected:
            diffs = [
                f"{k}: library {getattr(spec, k)!r} vs config {getattr(expected, k)!r}"
                for k in asdict(spec)
                if getattr(spec, k) != getattr(expected, k)
            ]
            raise ConfigError(
                "library does not match config; rerun `python -m synthetic_data.cli "
                "build-library`: " + "; ".join(diffs)
            )
        return spec

    @classmethod
    def load(cls, path: Path, expected: LibrarySpec | None = None) -> "Library":
        spec = cls.read_spec(path, expected)
        with np.load(path) as data:
            return cls(spec, data["images"])

    def prepared(
        self, blur_px: float, typical_ring: tuple[np.ndarray, np.ndarray] | None = None
    ) -> "Library":
        """A copy ready for composition: blurred, recentred, with its spot-shift and
        light-ring sweeps, and its light rings lowered to the real beads'.

        The Gaussian blur of ``blur_px`` stands in for what the scalar Mie model leaves
        out: spherical aberration from imaging beads in water through an oil objective, and
        the camera's own blur. Both remove high-angle detail, so real beads lack the model's
        sharp edge fringes.

        Each image is then moved so its visible centre (``visible_centre_px``) is the crop
        centre. Labels, the centre contrast, the radial profile and the spot shift all read
        the crop centre, and real beads are labeled and measured where they are seen.

        ``typical_ring`` (centre contrasts, ring heights; ``compose.typical_light_ring``)
        lowers the light rings (``with_lowered_light_rings``). The ``light_ring`` sweep keeps
        the heights the optics gave, so composition can refuse the depths ringed worst.
        """
        images = self.images
        if blur_px > 0:
            images = ndi.gaussian_filter(
                images, sigma=(0, 0, 0, blur_px, blur_px), mode="constant", cval=1.0
            ).astype(np.float32)
        images = recentred(images, visible_centre_px(self.spec, images))
        shift, ring = spot_shift_sweep(self.spec, images), light_ring_sweep(self.spec, images)
        if typical_ring is not None:
            images = with_lowered_light_rings(self.spec, images, *typical_ring)
        return Library(self.spec, images, shift, ring)

    def nearest_index(self, values: tuple[float, ...], value: float, name: str) -> int:
        arr = np.asarray(values)
        lo, hi = arr.min(), arr.max()
        if value < lo - 1e-9 or value > hi + 1e-9:
            raise ValueError(f"{name} {value} is outside the library range [{lo}, {hi}]")
        return int(np.argmin(np.abs(arr - value)))

    def lookup(self, depth_um: float, condenser_na: float, offset_na: float) -> np.ndarray:
        """Bead image (background 1): linear in depth, nearest in condenser NA and offset."""
        d = self.depths
        if depth_um < d[0] - 1e-9 or depth_um > d[-1] + 1e-9:
            raise ValueError(f"depth {depth_um} um is outside the library range [{d[0]}, {d[-1]}]")
        a = self.nearest_index(self.spec.condenser_nas, condenser_na, "condenser NA")
        b = self.nearest_index(self.spec.offsets_na, offset_na, "illumination offset")
        pos = np.interp(depth_um, d, np.arange(len(d)))
        i0 = int(min(math.floor(pos), len(d) - 2)) if len(d) > 1 else 0
        frac = pos - i0
        if len(d) == 1:
            return self.images[0, a, b].astype(np.float64)
        return (1 - frac) * self.images[i0, a, b] + frac * self.images[i0 + 1, a, b]


def visible_centre_px(spec: LibrarySpec, images: np.ndarray) -> np.ndarray:
    """How far (px, along +x) every entry's bead is seen from the crop centre.

    Light tilted by the illumination offset carries a bead's image sideways between the bead
    and the focal plane, by depth x tan(tilt). The centre of the dark ring, fitted as in the
    real videos (``measure.ring_centre``) from that position, refines it: near focus the ring
    sits up to 4 px further on. Where the fit finds no ring, the geometric value stands.
    """
    from synthetic_data.measure import ring_centre  # local: measure imports appearance only

    radius = spec.bead_radius_um / spec.pixel_um
    c = spec.crop_px // 2
    out = np.zeros(images.shape[:3])
    for i, a, b in np.ndindex(*images.shape[:3]):
        if spec.offsets_na[b] == 0:
            continue  # on-axis light keeps the bead on the crop centre
        tilt = math.asin(spec.offsets_na[b] / spec.n_medium)
        shift = spec.depths_um[i] * math.tan(tilt) / spec.pixel_um
        ring = ring_centre(images[i, a, b].astype(np.float64) - 1.0, (c + shift, c), radius)
        out[i, a, b] = shift if ring is None else ring[0] - c
    return out


def recentred(images: np.ndarray, shift_px: np.ndarray) -> np.ndarray:
    """``images`` (background 1) each moved by ``-shift_px`` along x, to sub-pixel."""
    out = images.copy()
    size = images.shape[-1]
    for idx in np.ndindex(*images.shape[:3]):
        if shift_px[idx] == 0:
            continue
        out[idx] = cv2.warpAffine(
            images[idx],
            np.array([[1.0, 0.0, -shift_px[idx]], [0.0, 1.0, 0.0]]),
            (size, size),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=1.0,
        )
    return out


def light_ring_sweep(spec: LibrarySpec, images: np.ndarray) -> np.ndarray:
    """Light-ring height (``appearance.light_ring``) of every entry, from the bead's edge to
    1.5 diameters as for the real beads."""
    radius = spec.bead_radius_um / spec.pixel_um
    out = np.empty(images.shape[:3])
    for idx in np.ndindex(*images.shape[:3]):
        profile = radial_profile_of(images[idx].astype(np.float64), math.ceil(3 * radius))
        out[idx] = light_ring(profile - 1.0, radius)
    return out


RING_FADE_RADII = 0.25  # width over which the lowering sets in, from the bead's edge out


def with_lowered_light_rings(
    spec: LibrarySpec, images: np.ndarray, centre_contrast: np.ndarray, height: np.ndarray
) -> np.ndarray:
    """``images`` (background 1) with the light beyond each bead's edge compressed to at most
    the real beads' typical ring ``height`` at the entry's centre contrast (interpolated).

    The model rings every bead at every depth and condenser NA: 0.03-0.06 around
    bright-centred beads and 0.14-0.29 around dark-centred ones, against about 0.02 around
    real bright-centred ones. No choice of depth avoids that, so this is an empirical correction, not
    optics. Light above background is compressed smoothly (h tanh(c / h)), fading in over
    ``RING_FADE_RADII`` so a bright spot that reaches the edge keeps its shape. The bead
    itself and everything darker than the background, dark ring included, are untouched.
    """
    radius = spec.bead_radius_um / spec.pixel_um
    c = spec.crop_px // 2
    y, x = np.ogrid[-c : c + 1, -c : c + 1]
    r = np.hypot(x, y)
    core = r <= radius / 3.0
    u = np.clip((r - radius) / (RING_FADE_RADII * radius), 0.0, 1.0)
    fade = (u * u * (3.0 - 2.0 * u)).astype(np.float32)
    out = images.copy()
    for idx in np.ndindex(*images.shape[:3]):
        contrast = images[idx] - 1.0
        h = max(float(np.interp(contrast[core].mean(), centre_contrast, height)), 1e-6)
        excess = contrast - h * np.tanh(contrast / h)
        out[idx] -= np.where(contrast > 0, fade * excess, 0.0).astype(np.float32)
    return out


def spot_shift_sweep(spec: LibrarySpec, images: np.ndarray) -> np.ndarray:
    """Spot shift along +x (px) for every entry; NaN where the bead has no bright spot.

    Measured with the same ring-centre and spot method as the real videos
    (``measure.spot_offset``) on the noise-free image, so composition can map a measured
    px offset to the library's NA offset.
    """
    from synthetic_data.measure import spot_offset  # local: measure imports appearance only

    radius = spec.bead_radius_um / spec.pixel_um
    c = spec.crop_px // 2
    out = np.full(images.shape[:3], np.nan)
    for idx in np.ndindex(*images.shape[:3]):
        contrast = images[idx].astype(np.float64) - 1.0
        if contrast[c - 2 : c + 3, c - 2 : c + 3].mean() <= 0.05:
            continue  # not bright-centred
        found = spot_offset(contrast, (c, c), radius)
        if found is not None:
            out[idx] = found[0]
    return out


def radial_profile_of(image: np.ndarray, rmax: int | None = None) -> np.ndarray:
    """Azimuthal mean around the image centre pixel: ``appearance.radial_profile``, the
    profile real beads are measured with, centred on a library image."""
    c = image.shape[0] // 2
    return radial_profile(image, (c, c), rmax or c)
