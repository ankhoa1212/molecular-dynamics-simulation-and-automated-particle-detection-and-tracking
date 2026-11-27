from pathlib import Path

import numpy as np
import pytest
import yaml

from synthetic_data.config import ConfigError, load_config
from synthetic_data.realism import (
    FrameSet,
    beats,
    old_renderer_frames,
    psd_against_real,
    psd_similarity,
    real_bright_profile,
    summarize_set,
)

from beads import bright, dark, frame

REPO = Path(__file__).resolve().parents[2]


def _inputs():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(96, 128))
    b = np.cumsum(rng.normal(size=(96, 128)), axis=1)
    yy, xx = np.mgrid[:96, :128]
    c = np.sin(xx / 3.0) + np.cos(yy / 5.0) + 0.1 * rng.normal(size=(96, 128))
    return a, b, c


# Values from verification/compare_renders.py's compute_psd_similarity on the same inputs
# (run in verification/.venv, 2026-11-25); the copy must agree.
REFERENCE = [
    (0.999999871167, 0.034157494157),
    (0.999616801847, 0.636121353717),
    (0.99960993781, 0.222726038965),
    (1.0, 1.0),
]


def test_psd_copy_matches_the_original():
    a, b, c = _inputs()
    for (x, y), expected in zip(((a, b), (b, c), (a, c), (c, c)), REFERENCE):
        low, mid, high = psd_similarity(x, y)
        assert (low, mid) == pytest.approx(expected, abs=1e-9)
        assert np.isnan(high)


def test_real_frame_against_itself_scores_one_and_zero_profile_error():
    cfg = load_config()
    image = frame((400, 500), [bright((120.0, 150.0)), bright((360.0, 260.0))], seed=1)
    png = (255 * (image - image.min()) / np.ptp(image)).astype(np.uint8)
    real = FrameSet("real", [image], [png], [2])
    psd = psd_against_real(real, real)
    np.testing.assert_allclose(psd[0, :2], [1.0, 1.0])
    profile = np.array(summarize_set(cfg, real, np.zeros(5))["bright_profile"])
    summary = summarize_set(cfg, real, profile)
    assert summary["profile_rms"] == pytest.approx(0.0, abs=1e-12)


def test_bright_centre_contrast_spread_tracks_bead_appearance_and_skips_dark_beads():
    cfg = load_config()
    centres = [(100.0, 100.0), (100.0, 300.0), (300.0, 100.0), (300.0, 300.0)]

    def summary(cores):
        beads = [dict(bright(c), core=k) for c, k in zip(centres, cores)]
        image = frame((400, 500), beads + [dark((200.0, 420.0))], seed=2)
        png = (255 * (image - image.min()) / np.ptp(image)).astype(np.uint8)
        return summarize_set(cfg, FrameSet("t", [image], [png], [5]), None)

    alike, spread = summary([1.0] * 4), summary([0.4, 0.8, 1.2, 1.6])
    assert alike["bright_centre_contrast_iqr"] < 0.05
    assert spread["bright_centre_contrast_iqr"] > 0.3
    # The dark bead (negative centre) stays out of the bright statistics.
    assert alike["bright_centre_contrast_median"] > 0.5


def test_old_renderer_gets_a_dump_path_that_works_from_its_own_directory(tmp_path, monkeypatch):
    import shutil
    import subprocess

    import cv2

    from synthetic_data import realism

    repo = tmp_path / "repo"
    (repo / "lammps-scripts").mkdir(parents=True)
    python = repo / "verification" / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    shutil.copy(REPO / "verification" / "config.yaml", repo / "verification" / "config.yaml")
    cfg = load_config()
    cfg["paths"]["lammps_parser_dir"] = str(repo / "lammps-scripts")
    work = tmp_path / "work"
    (work / "scenes").mkdir(parents=True)
    (work / "scenes" / "d.lammpstrj").write_text(
        "ITEM: TIMESTEP\n0\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 8\n-0.5 0.5\n"
    )
    monkeypatch.chdir(work)

    def fake_run(args, cwd, check):
        dump = Path(args[args.index("--lammps") + 1])
        assert (Path(cwd) / dump).exists()
        out = Path(
            yaml.safe_load(Path(args[args.index("--config") + 1]).read_text())["synthetic"][
                "output_dir"
            ]
        )
        out.mkdir(parents=True)
        cv2.imwrite(
            str(out / "frame_00000.png"),
            (60 * frame((200, 250), [bright((100.0, 120.0))]) / 1000).astype(np.uint8),
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    frames = realism.old_renderer_frames(
        cfg, Path("scenes/d.lammpstrj"), 1, tmp_path / "old", seed=0
    )
    assert len(frames.png) == 1


def test_realism_frames_use_the_real_class_mix_without_touching_the_training_config(tmp_path):
    from synthetic_data.realism import at_real_class_mix

    cfg = load_config()
    calibration = tmp_path / "real.yaml"
    calibration.write_text(
        yaml.safe_dump(
            {"class_fractions": {"value": {"bright": 0.98, "faint": 0.005, "dark": 0.015}}}
        )
    )
    cfg["measure"]["calibration_file"] = str(calibration)
    training_mix = dict(cfg["compose"]["class_mix"])
    out = at_real_class_mix(cfg)
    assert out["compose"]["class_mix"] == {"bright": 0.98, "faint": 0.005, "dark": 0.015}
    assert cfg["compose"]["class_mix"] == training_mix
    calibration.write_text(yaml.safe_dump({}))
    with pytest.raises(ConfigError, match="class fractions"):
        at_real_class_mix(cfg)


def test_beats_requires_the_gap_to_exceed_seed_spread():
    a = {"mean": 0.80, "spread": 0.02}
    assert beats(a, {"mean": 0.75, "spread": 0.03}, higher_is_better=True) is True
    assert beats(a, {"mean": 0.79, "spread": 0.03}, higher_is_better=True) is False
    assert (
        beats({"mean": 0.1, "spread": 0.01}, {"mean": 0.2, "spread": 0.01}, higher_is_better=False)
        is True
    )
    assert (
        beats({"mean": 0.8, "spread": float("nan")}, {"mean": 0.1, "spread": float("nan")}, True)
        is None
    )


def test_missing_inputs_raise_clear_errors(tmp_path):
    cfg = load_config()
    cfg["measure"]["calibration_file"] = str(tmp_path / "missing.yaml")
    with pytest.raises(ConfigError, match="run `python -m synthetic_data.cli measure`"):
        real_bright_profile(cfg)
    cfg["paths"]["lammps_parser_dir"] = str(tmp_path / "repo" / "lammps-scripts")
    with pytest.raises(ConfigError, match="verification/.venv|uv sync"):
        old_renderer_frames(cfg, tmp_path / "dump.lammpstrj", 1, tmp_path / "old", 0)


def test_fit_appearance_finds_the_blur_the_targets_came_from(small_library):
    # Targets: the pooled statistics of a uniform mix at blur 4. The best row must be blur 4
    # with near-zero residuals; the unblurred library must not fit as well.
    from synthetic_data.appearance import AppearanceRule
    from synthetic_data.compose import (
        BrightMix,
        BrightTargets,
        centre_contrasts,
        library_profiles,
        mix_residuals,
        optical_classes,
    )
    from synthetic_data.realism import fit_appearance

    rule = AppearanceRule.from_config(load_config())
    lib = small_library.blurred(4.0)
    classes = optical_classes(lib, rule, 10.0)
    support = np.all(classes[:, 0, :] == "bright", axis=1)
    assert support.sum() >= 2
    pz = support / support.sum()
    pb = np.full(len(lib.spec.offsets_na), 1 / len(lib.spec.offsets_na))
    w = pz[:, None] * pb[None, :]
    shifts = np.abs(lib.spot_shift_px[:, 0, :])
    centres = centre_contrasts(lib, rule)[:, 0, :]
    profiles = library_profiles(lib, 0, 30)
    ok = np.isfinite(shifts) & (w > 0)
    xs = np.percentile(shifts[ok], [30, 60, 85])
    xc = np.percentile(centres[support], [30, 60, 85])
    cdf_s = [
        (w * (ok & (np.nan_to_num(shifts, nan=np.inf) <= x))).sum() / (w * ok).sum() for x in xs
    ]
    cdf_c = [(w * (centres <= x)).sum() for x in xc]
    targets = BrightTargets(
        spot_offset_px={f"p{100 * q:.6g}": x for q, x in zip(cdf_s, xs)},
        centre_contrast={f"p{100 * q:.6g}": x for q, x in zip(cdf_c, xc)},
        profile=np.einsum("zbr,zb->r", profiles, w),
    )
    exact = mix_residuals(
        BrightMix(pz, pb),
        classes,
        centre_contrasts(lib, rule),
        lib.spot_shift_px,
        profiles,
        0,
        targets,
    )
    assert max(exact.values()) < 1e-5  # percentile keys carry 6 significant digits
    rows = fit_appearance(small_library, [0.0, 4.0], [0.7], rule, 10.0, targets, top=10)
    assert rows[0]["blur_px"] == 4.0 and rows[0]["score"] < 0.03
    assert rows[1]["blur_px"] == 0.0 and rows[1]["score"] > rows[0]["score"] + 0.02
