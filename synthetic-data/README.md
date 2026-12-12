# synthetic-data

Generates labeled synthetic brightfield frames of 2 µm polystyrene beads for training RF-DETR and YOLOv12, at the real microscope's pixel scale (0.045 µm/px) and frame size (3200x2200). It also measures the real videos it imitates, checks how many beads the current labels miss, writes tracked sequences for `verification/benchmark.py`, and runs the pilot that decides whether synthetic frames help. Tracked in issue #63.

## Setup

```bash
cd synthetic-data
uv sync
uv run pytest tests/ -v
```

- The repo's top-level `data` symlink must point at the dataset root (see the top-level README). The generator reads the raw recordings under `data/2um-automatic-particle-detection-lodestar-data/`, the labels in `data/2um-coco-merged/`, and the human-verified labels in `data/2um-human-verified/` (the extracted `RESULTS.zip`).
- LAMMPS (with the BROWNIAN package) is needed only for `lammps-scenes`: set `lammps.binary` in `config.yaml`, or `$LAMMPS_BINARY`, or put `lmp` on `PATH`. Tests that run it skip without it.
- The realism report's old-renderer comparison runs `verification/render.py` in `verification/.venv` (`uv sync` in `verification/`).

## Pipeline

Run from `synthetic-data/`, with `uv run python -m synthetic_data.cli <command>`. Outputs go to the gitignored `output/`.

| Step | Command | Writes | Time |
|---|---|---|---|
| 1. Measure the real videos | `measure` | `calibration/real-2um.yaml` | ~10 min |
| 2. Simulate bead positions | `lammps-scenes --ranks 6` | `output/lammps/scene_phi*.lammpstrj` | ~5 min |
| 3. Build the bead library | `build-library` | `output/library/bead-2um.npz` | ~2-3 h |
| 4. Generate training frames | `generate --run NAME --frames N --workers 12` | `output/synthetic/NAME/` | ~5 s/frame/core |
| 5. Check realism | `realism-report --old-renderer-dump output/lammps/scene_phi0.40_seed1.lammpstrj` | `output/realism/` | ~10 min |
| 6. Tracked sequences | `sequence --run NAME --frames N` | `output/sequences/NAME/` | ~5 s/frame |
| 7. Label coverage | `label-coverage` | `output/label_coverage/` | ~10 min |
| 8. Pilot | `pilot-calibrate`, `pilot-build`, `pilot-score` | `output/pilot/` | see below |

`check-config` validates `config.yaml` and prints it. Input problems (a bad config, a missing input, a refused video) exit with status 2 and a one-line message. Rerunning `generate` with the same run name resumes it; `output/synthetic/<run>/run.json` fingerprints the config, library, calibration targets and LAMMPS scenes, and a run made from different inputs (or asked for fewer frames than it holds) is refused rather than mixed. After a new library or measurement, `fit-appearance` (~20 s) ranks `optics.aberration_blur_px` and `compose.condenser_na` choices against the real beads; frames fit their bright-bead depth and illumination-offset mix automatically.

## How it works

- **Bead appearance** (`library.py`, `mie.py`): exact Mie scattering of a 1 µm-radius polystyrene sphere (n 1.59) in water, imaged by the NA 1.45 objective. Light scattered into water reaches the objective only up to NA 1.33, computed at 0.98 x 1.33. Images are averaged over the condenser aperture (a disk of illumination directions) and a 0.50-0.65 µm band. A 5 px Gaussian blur stands in for the aberration of imaging water through an oil objective. That gives the soft core and shallow ring of the real beads. Moving the disk's centre off axis shifts the bright spot, as in the real videos. The library holds images over depth (-2.5 to 3.0 µm), condenser NA (0.25-0.7) and illumination offset (0-0.2 NA), so frames need no Mie solve. `fit-appearance` ranks blur and condenser NA by how well the fitted bead mix (below) reproduces the real bright beads; frames use a 5 px blur at NA 0.25 and 0.32.
- **Scenes** (`geometry.py`, `lammps_runs.py`, `lammps/scene.in`): bead positions come from dedicated overdamped-Brownian LAMMPS runs in a periodic box larger than the 72x50 bead-diameter frame. Area fractions run from 0.1 to 0.6 (about 450-2,700 beads per frame; real frames hold 683-2,836 detected beads, and the detector undercounts dense packing). At 2 kT attraction the beads form touching branched clusters with voids, as in the real videos; above about 0.7 they would crystallize, which real frames never show. Positions can also come from random sequential addition. One length unit is one bead diameter, so the single pixel-scale value sets both bead size and spacing.
- **Composition** (`compose.py`): per frame, a condenser NA, illumination offset and direction, background level and gentle gradient are drawn. Per bead, an appearance class is drawn (bright, faint or dark-centred, by `compose.class_mix`), then a depth that gives that class. A bright bead's spot shift, brightness and outer fringe depend strongly on its depth, and real beads sediment, so bright depths and the frame's offset are not uniform: `fit_bright_mix` fits their weights so that, pooled over frames, the spot offset and centre contrast distributions and the isolated bead's mean radial profile match the real ones in the calibration file. Faint and dark depths are uniform; real frames hold too few such beads to fit. Bead contrasts add up, then Poisson-like shot noise and read noise are applied in 12-bit units, the 4095 ceiling clips, and each frame is min-max stretched to 8 bits as `data-setup/extract_frames.py` does for the real frames.
- **One appearance rule** (`appearance.py`): label-free bead finding (trackpy on the background-normalized contrast, bright and dark passes), visibility (peak contrast over noise) and class (sign of the centre contrast, or faint) are computed the same way for real, synthetic and scored beads. On the verified 80% crops it finds 90% of the reviewers' beads within half a diameter.
- **Labels** (`export.py`): a bead is labeled when its centre is inside the frame and its visibility is at least `labels.visibility_threshold`. Boxes are 40x40 px on the true centre, unclipped at the edge, like the real labels. Frames come in the merged-COCO layout (`rf-detr/dataset.py` selects them by the `synthetic-NAME` prefix) and the per-video YOLO layout (`data-setup/yolo_split.py` finds `synthetic-NAME_dataset/`). Per-frame metadata keeps every bead, labeled or not, with its depth, visibility and class.

## Measurements (`calibration/real-2um.yaml`)

`measure` reads raw 16-bit frames of the 9 training and 2 validation videos. It never reads the test split or the two verified videos (R18). Every value carries its method, sources and date. Headline numbers from the 2026-11-25 run:

| Quantity | Value |
|---|---|
| Background (bead-free) | 1,312-2,311 ADU (5th-95th percentile) |
| Noise sigma | 22-30 ADU, shot-noise dominated |
| Saturated pixels | median 0.4%, up to 9% in the brightest videos |
| Classes | 98% bright-centred, 0.5% faint, 1.3% dark-centred (the faint and dark detections are mostly noise and debris) |
| Isolated bright bead | centre +0.96, zero near 17 px, ring -0.27 near 23 px |
| Spot offset | median 1.5 px, 90th percentile 4.9 px |
| Per-frame displacement (isolated) | median 8.5 px |
| Nearest neighbour | median 1.03 diameters |
| Beads per frame (detected) | 683-2,836 (5th-95th percentile) |
| Bright centre contrast | 0.28 / 0.72 / 1.07 (25th / 50th / 75th percentile) |

## Pilot

Four groups train on the same real videos: the training split minus both verified videos. Each group adds one thing to the one before it:

| Group | Training data |
|---|---|
| R | original LodeSTAR labels (baseline) |
| A | R plus photometric augmentation (`pilot.augmentation`) |
| L | A plus a box for every visible, ringed bead LodeSTAR missed (see below) |
| S | L plus `pilot.synthetic_frames` synthetic frames, trained for proportionally fewer epochs |

S's extra frames would otherwise give it more optimizer steps per epoch. R and A were still improving at the 50-epoch cap, so `pilot-build` scales S's epochs and early-stopping patience by real training frames over S's training frames (540 / 1,080 gives 25 epochs, patience 5), and every group gets the same number of steps. L and S also pick their best checkpoint against validation frames carrying L's added labels; corrected validation labels are part of the label-fix treatment.

What group L corrects, measured on the verified 80% crops (`pilot-calibrate` records it): LodeSTAR misses about 13% of the reviewers' beads, almost all bright-centred beads in dense packing. Group L adds a detection only when its dark ring closes all the way round (`dark_all_around`). That keeps the boxes off the plateaus and hollows beside bright beads, debris and smudges: on the crops, 93% of the additions are real beads (164 of 176), against 70% (302 of 429) without the ring test, which still adds 54% of the real ones. Beads touching several neighbours, whose rings break, stay unlabeled. Real faint and dark-centred beads are under 2% of beads, and most label-free "faint" or "dark" detections in the training videos are debris or noise, not beads: the label-coverage check's 2-3% coverage for those classes reflects that, not thousands of missed beads.

1. `pilot-calibrate` tries to recover the reviewers' faint-bead rule from the verified 80% crops. In those crops every bead was labeled (the faintest at 22.6 noise sigmas), so the rule isn't identified and `labels.visibility_threshold` keeps its stand-in of 3.0.
2. `generate --run pilot --frames 540 --workers 12`, then `pilot-build --workers 12`. This writes `output/pilot/{R,A,L,S}/`, each with a merged-COCO set, a YOLO split and one complete RF-DETR config per seed. It also writes `output/pilot/L/overlays/` for a visual check of the added boxes.
3. Train each group and seed: `cd rf-detr && uv run python train.py --config ../synthetic-data/output/pilot/<G>/rf_detr_config_seed<k>.yaml`. Train a group's seeds one after another: `train.py` rebuilds the group's `coco/split/` at start, so parallel runs of one group would race on it.
4. Run each model on the 100% Redo recording, for example with `particle-tracking/track.py --input <raw TIFF> --checkpoint <best> --stub-filter 1`, and save its detections as `<G>_seed<k>.csv` with columns `frame, x, y` (`tracks.csv` has them). Keep `--stub-filter 1`: the default drops short tracks, and faint and dark beads that flicker in and out would then count as missed by the detector.
5. `pilot-score --predictions <dir>` reads only `<G>_seed<k>.csv` files for groups R, A, L and S. It refuses any other CSV in the folder (such as a `tracks.csv` or a backup like `S_seed1_old.csv`) and two files for one seed, since an extra file would count as another seed. It scores against the verified centres within half a diameter, over every verified frame: a frame with no predictions counts its beads as missed (`frames_without_predictions` reports how many). It prints the report as JSON. It reports recall per appearance class, precision and F1, and the verdict. A gap counts only beyond seed spread. The go/no-go gate (`gate`, and the headline `outcome`) is the requirements' R22: S must beat A on faint + dark recall and must not lose F1 to A. `f1` and `rare_recall` each also describe the full S, L, A ordering, which shows whether a gain comes from the synthetic frames or from L's label fixes. The faint + dark sample size is reported with them.

The first pilot (2026-12-04, commit bd15241) trained L and S without augmentation and added every visible unlabeled detection. S beat A on faint + dark recall (8.9% vs 1.3%) but lost F1 (0.838 vs 0.843): most of the extra detections were background gaps, smudges and dark dots, learned from L's false additions (#63). Groups R and A are unchanged since, so their predictions carry over.

## Sequences and the benchmark

`sequence` writes `frames/frame_*.png`, `ground_truth.json` and `ground_truth_tracks.csv` in the formats `verification/render.py` produces, plus `trajectories.csv` with every bead. `params.json` is written last, so a sequence folder without it is incomplete (a rerun clears the old ground truth before rendering). Score it with `verification/benchmark.py --frames <seq>/frames --ground-truth <seq>/ground_truth.json --ground-truth-tracks <seq>/ground_truth_tracks.csv`. Use a copy of `verification/config.yaml` with these changes, so matching is at half a bead diameter (22.2 px):

- `dataset_profile: <repo>/dataset-profiles/synthetic-brightfield-2um.yaml`;
- `benchmark.match_distance: 22.2` (detection metrics);
- `tracking.matching_threshold_radii: 5.55` (MOTA/IDF1 match at radii x `synthetic.psf_sigma` 4.0 = 22.2 px);
- for `--model-type trackpy`, remove `benchmark.trackpy.diameter` (7 px, tuned for the old renders) so it derives from the profile (27 px).

Checked end to end on a 15-frame sequence (exploratory library) with both `--tracker trackpy` and `--tracker bytetrack`.

## Known limits

- Scalar imaging ((S1 + S2)/2) and a flat wavelength band; condenser NA, spectrum and camera gain are unknown (#63) and bracketed by ranges.
- Motion blur isn't rendered. Measured elongation is small (median 1.05) and only weakly tied to displacement (r = 0.28).
- Touching beads add contrast; multiple scattering between them isn't modeled.
- Realism report (2026-11-25, at the real class mix): PSD mid-band 0.93 (bar 0.85, old renderer 0.56); isolated-profile RMS 0.067 (old renderer 0.25); spot offset median 1.86 px vs real 1.63, and bright centre contrast median 0.70 vs 0.75, both within seed spread; saturated pixels median 0.5% vs 0.4% real. Bright beads vary more than real ones (centre-contrast IQR 1.21 vs 0.76): each real video has one focus and exposure, while every synthetic frame draws from the depths pooled over all videos.
- Defocused (faint and dark-centred) beads follow the optics but can't be checked: real frames hold almost none, and their faint and dark detections are noise and debris.
- The background is flat plus a gentle gradient. Real frames also carry slow structure (out-of-focus debris, fibres, illumination flicker) on scales above a few pixels: it raises the spread of consecutive-frame differences from 27.6 to 37.2 ADU. Camera noise itself is white (lag-1 about -0.01 with a 3 px high-pass, as for white noise).
